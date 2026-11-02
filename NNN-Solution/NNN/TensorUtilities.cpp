#include "pch.h"
#include "Tensor.h"
#include "MathUtils.h"

/* Utilities */

// Returns the tensor instance to write the result of the current autograd graph operation into.
std::shared_ptr<Tensor> Tensor::get_result_tensor(const std::shared_ptr<Tensor>& owner, const std::vector<int>& dims, bool requires_grad)
{
	if (!inference) // only reuse result tensor allocations if not in inference mode
	{
		owner->prepare_forward();

		const bool new_op = owner->_results.size() <= (size_t)owner->_op_index;

		std::shared_ptr<Tensor> result;
		if (new_op) // create new result tensor allocation if result tensor has not yet been cached for the operation
		{
			result = std::make_shared<Tensor>(dims, requires_grad);
			owner->_results.push_back(result);
		}
		else // attempt to reuse the existing result tensor allocation for the operation
		{
			result = owner->_results[owner->_op_index];

			// Ensure existing result tensor allocation dimensions match required dimensions
			bool shape_mismatch = (size_t)result->rank() != dims.size();
			if (!shape_mismatch)
			{
				const size_t dims_length = dims.size();
				for (size_t i = 0; i < dims_length; ++i)
				{
					if (result->dimensions()[i] != dims[i])
					{
						shape_mismatch = true;
						break;
					}
				}
			}

			if (shape_mismatch) // create new result tensor allocation
			{
				result = std::make_shared<Tensor>(dims, requires_grad);
				owner->_results[owner->_op_index] = result; // overwrite invalid allocation
			}
			else // reuse existing result tensor allocation
			{
				result->clear_graph(); // clear previous autograd graph connections
			}
		}

		owner->_op_index++;

		return result;
	}
	else
	{
		return std::make_shared<Tensor>(dims, requires_grad);
	}
}

std::shared_ptr<Tensor> Tensor::mask_actions(const std::shared_ptr<Tensor>& q_values, const std::vector<int>& actions)
{
	const size_t batch_size = actions.size();
	const int action_count = q_values->_dimensions.back();

	std::shared_ptr<Tensor> result = get_result_tensor(q_values, std::vector<int>{(int)batch_size, 1}, q_values->requires_grad);

	// Extract Q Value at action index per batch
	for (size_t i = 0; i < batch_size; ++i)
	{
		result->_data[i] = q_values->_data[i * action_count + actions[i]];
	}

	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(q_values);

		// Gradient calculation -> map result gradient to corresponding index in Q Values tensor
		result->_backward = [q_values, actions, result, batch_size, action_count]()
			{
				if (!q_values->requires_grad) return;

				for (size_t i = 0; i < batch_size; ++i)
				{
					q_values->_grad[i * action_count + actions[i]] += result->_grad[i];
				}
			};
	}

	return result;
}

int Tensor::arg_max(const std::shared_ptr<Tensor>& t)
{
	int index = 0;
	float max = t->_data[0];

	const int element_count = t->element_count();
	for (int i = 1; i < element_count; ++i) // find highest value sequentially
	{
		if (t->_data[i] > max)
		{
			index = i;
			max = t->_data[i];
		}
	}

	return index;
}

std::shared_ptr<Tensor> Tensor::sum(const std::shared_ptr<Tensor>& t)
{
	std::shared_ptr<Tensor> result = get_result_tensor(t, std::vector<int>(1, 1), t->requires_grad); // dims: {1} — scalar result

	// Compute sum of data vector
	result->_data[0] = MathUtils::vector_sum(t->_data);

	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Gradient calculation function -> dr/dt = 1
		result->_backward = [t, result]()
			{
				if (!t->requires_grad) return;

				MathUtils::vector_add(t->_grad, result->_grad[0]);
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::mean(const std::shared_ptr<Tensor>& t)
{
	std::shared_ptr<Tensor> result = get_result_tensor(t, std::vector<int>(1, 1), t->requires_grad); // dims: {1} - scalar result

	// Compute mean of data vector
	result->_data[0] = MathUtils::vector_sum(t->_data) / (float)t->element_count();

	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Gradient calculation function -> dr/dt = 1 / n
		result->_backward = [t, result]()
			{
				if (!t->requires_grad) return;

				const float rg = result->_grad[0] / (float)t->element_count();
				MathUtils::vector_add(t->_grad, rg);
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::transpose(const std::shared_ptr<Tensor>& t, const std::vector<int>& axes)
{
	// Compute result dimensions
	std::vector<int> result_dims(t->rank());
	const size_t axes_length = axes.size();
	for (size_t i = 0; i < axes_length; ++i)
	{
		result_dims[i] = t->_dimensions[axes[i]];
	}

	std::shared_ptr<Tensor> result = get_result_tensor(t, result_dims, t->requires_grad);

	thread_local std::vector<int> src_indices;
	thread_local std::vector<int> dst_indices;
	src_indices.resize(axes_length);
	dst_indices.resize(axes_length);

	const int element_count = t->element_count();

	// Remap source indices to destination indices and copy data
	for (int i = 0; i < element_count; ++i)
	{
		t->get_full_indices(i, src_indices.data());

		for (size_t j = 0; j < axes_length; ++j)
		{
			dst_indices[j] = src_indices[axes[j]];
		}

		result->_data[result->linear_index(dst_indices)] = t->_data[i];
	}

	// Connect result to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Precompute inverse permutation order for gradient calculation
		auto inv_axes = std::make_shared<std::vector<int>>(axes_length);
		for (size_t i = 0; i < axes_length; ++i)
		{
			inv_axes->operator[](axes[i]) = (int)i;
		}

		// Gradient calculation -> map result gradient to input gradient using inverse permutation order
		result->_backward = [t, result, inv_axes, axes_length, element_count]()
			{
				if (!t->requires_grad) return;

				thread_local std::vector<int> grad_src_indices;
				thread_local std::vector<int> grad_dst_indices;
				grad_src_indices.resize(axes_length);
				grad_dst_indices.resize(axes_length);

				// Map result gradient to input gradient
				for (int i = 0; i < element_count; ++i)
				{
					result->get_full_indices(i, grad_src_indices.data());
					for (size_t j = 0; j < axes_length; ++j)
					{
						grad_dst_indices[j] = grad_src_indices[inv_axes->operator[](j)];
					}
					t->_grad[t->linear_index(grad_dst_indices)] += result->_grad[i];
				}
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::transpose(const std::shared_ptr<Tensor>& t)
{
	// Default permutation order: reverse all axes
	std::vector<int> axes(t->rank());
	const size_t axes_length = axes.size();
	for (size_t i = 0; i < axes_length; ++i)
	{
		axes[i] = (int)axes_length - (int)i - 1;
	}

	return transpose(t, axes);
}

std::shared_ptr<Tensor> Tensor::broadcast(const std::shared_ptr<Tensor>& t, const std::vector<int>& target_dims)
{
	// t->_dimensions must be a suffix of target_dims (eg. t->_dimensions = [16], target_dims = [32, 16])

	std::shared_ptr<Tensor> result = get_result_tensor(t, target_dims, t->requires_grad);

	const int stride = t->element_count();
	const int blocks = result->element_count() / stride;

	// Block-copy input data into result along each added dimension
	for (int b = 0; b < blocks; ++b)
	{
		std::copy(t->_data.begin(), t->_data.end(), result->_data.begin() + ((size_t)b * (size_t)stride));
	}

	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Gradient calculation -> accumulate result gradients corresponding to same value in pre-broadcasted input
		result->_backward = [t, result, stride, blocks]()
			{
				if (!t->requires_grad) return;

				for (int b = 0; b < blocks; ++b)
				{
					MathUtils::vector_add(t->_grad.data(), result->_grad.data() + (size_t)b * (size_t)stride, (size_t)stride);
				}
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::reshape(const std::shared_ptr<Tensor>& t, const std::vector<int>& new_dims)
{
	std::shared_ptr<Tensor> result = get_result_tensor(t, new_dims, t->requires_grad);

	// Copy linear input data into result - same underlying data layout just with different dimensions
	std::copy(t->_data.begin(), t->_data.end(), result->_data.begin());

	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Gradient calculation function -> dr/dt = 1 (no remaping required - identical linear data layout)
		result->_backward = [t, result]()
			{
				if (!t->requires_grad) return;

				MathUtils::vector_add(t->_grad, result->_grad);
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::flatten(const std::shared_ptr<Tensor>& t, int start_axis)
{
	// Compute linear size of flattened dimensions
	int flat_size = 1;
	for (int i = start_axis; i < t->rank(); ++i) flat_size *= t->_dimensions[i];

	// Compute result dimensions
	std::vector<int> new_dims(t->_dimensions.begin(), t->_dimensions.begin() + start_axis);
	new_dims.push_back(flat_size);

	return reshape(t, new_dims);
}

std::shared_ptr<Tensor> Tensor::wrap_batch(const std::shared_ptr<Tensor>& t)
{
	thread_local std::vector<int> batch_dims;
	batch_dims.resize((size_t)t->rank() + 1);
	batch_dims[0] = 1;
	for (size_t i = 0; i < t->_dimensions.size(); ++i) batch_dims[i + 1] = t->_dimensions[i];
	auto batch = std::make_shared<Tensor>(batch_dims, false);
	std::copy(t->_data.begin(), t->_data.end(), batch->_data.begin());
	return batch;
}

std::shared_ptr<Tensor> Tensor::pad(const std::shared_ptr<Tensor>& t, const std::vector<int>& padding_dims)
{
	const size_t spatial_rank = t->_dimensions.size() - 2;

	// Compute output dimensions
	std::vector<int> result_dims(t->_dimensions);
	for (size_t i = 0; i < spatial_rank; ++i)
	{
		result_dims[i + 1] += padding_dims[i * 2] + padding_dims[i * 2 + 1];
	}
	
	auto result = get_result_tensor(t, result_dims, t->requires_grad);

	const size_t channels = t->_dimensions.back();
	const size_t batches = t->_dimensions[0];

	std::vector<size_t> spatial_strides(spatial_rank);
	spatial_strides[spatial_rank - 1] = 1;
	for (size_t d = spatial_rank - 1; d-- > 0; )
	{
		spatial_strides[d] = spatial_strides[d + 1] * t->_dimensions[d + 2];
	}

	std::vector<int> front_offsets(spatial_rank);
	for (size_t i = 0; i < spatial_rank; ++i)
	{
		front_offsets[i] = padding_dims[i * 2];
	}

	size_t input_spatial_size = 1;
	for (size_t i = 0; i < spatial_rank; ++i)
	{
		input_spatial_size *= t->_dimensions[i + 1];
	}

	std::fill(result->_data.begin(), result->_data.end(), 0.0f);

	// Copy input values into padded result
	for (size_t b = 0; b < batches; ++b)
	{
		const size_t input_base = b * t->_strides[0];
		const size_t result_base = b * result->_strides[0];

		for (size_t s = 0; s < input_spatial_size; ++s)
		{
			size_t result_spatial_offset = 0;
			for (size_t d = 0; d < spatial_rank; ++d)
			{
				const size_t dim_size = t->_dimensions[d + 1];

				const size_t coord = (s / spatial_strides[d]) % dim_size;
				result_spatial_offset += (coord + front_offsets[d]) * result->_strides[d + 1];
			}

			const size_t input_offset = input_base + s * channels;
			const size_t result_offset = result_base + result_spatial_offset;

			std::copy_n(t->_data.begin() + input_offset, channels, result->_data.begin() + result_offset);
		}
	}
	
	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Gradient calculation function -> crop grad_r back down to input's region and accumulate
		result->_backward = [t, padding_dims, spatial_rank, spatial_strides, input_spatial_size, result, front_offsets, channels, batches]()
			{
				if (!t->requires_grad) return;

				for (size_t b = 0; b < batches; ++b)
				{
					const size_t input_base = b * t->_strides[0];
					const size_t result_base = b * result->_strides[0];

					for (size_t s = 0; s < input_spatial_size; ++s)
					{
						size_t result_spatial_offset = 0;
						for (size_t d = 0; d < spatial_rank; ++d)
						{
							const size_t dim_size = t->_dimensions[d + 1];
							const size_t coord = (s / spatial_strides[d]) % dim_size;
							result_spatial_offset += (coord + front_offsets[d]) * result->_strides[d + 1];
						}

						const size_t input_offset = input_base + s * channels;
						const size_t result_offset = result_base + result_spatial_offset;

						for (size_t c = 0; c < channels; ++c)
						{
							t->_grad[input_offset + c] += result->_grad[result_offset + c];
						}
					}
				}
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::clip(const std::shared_ptr<Tensor>& t, float min, float max)
{
	std::shared_ptr<Tensor> result = get_result_tensor(t, t->dimensions(), t->requires_grad);

	// Clip input data into given range
	MathUtils::vector_clamp(t->_data, min, max, result->_data);

	// Connect result tensor to autograd graph if needed
	if (!inference && result->requires_grad)
	{
		result->_parents.push_back(t);

		// Gradient calculation function -> dr/dt = 1 (min <= t <= max); 0 (t < min, t > max)
		result->_backward = [t, result, min, max]()
			{
				if (!t->requires_grad) return;

				const size_t n = result->element_count();

				const float* __restrict p_tv = t->_data.data();
				float* __restrict p_tg = t->_grad.data();
				const __m256 reg_min = _mm256_set1_ps(min);
				const __m256 reg_max = _mm256_set1_ps(max);
				const float* __restrict p_rg = result->_grad.data();
				const __m256 reg_0 = _mm256_setzero_ps();

				// AVX2 SIMD vectorize gradient calculation
				size_t i = 0;
				for (; i + 32 <= n; i += 32)
				{
					_mm256_storeu_ps(&p_tg[i], _mm256_add_ps(_mm256_loadu_ps(&p_tg[i]), _mm256_blendv_ps(reg_0, _mm256_loadu_ps(&p_rg[i]), _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i]), reg_max, _CMP_LE_OS), _mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i]), reg_min, _CMP_GE_OS)))));
					_mm256_storeu_ps(&p_tg[i + 8], _mm256_add_ps(_mm256_loadu_ps(&p_tg[i + 8]), _mm256_blendv_ps(reg_0, _mm256_loadu_ps(&p_rg[i + 8]), _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i + 8]), reg_max, _CMP_LE_OS), _mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i + 8]), reg_min, _CMP_GE_OS)))));
					_mm256_storeu_ps(&p_tg[i + 16], _mm256_add_ps(_mm256_loadu_ps(&p_tg[i + 16]), _mm256_blendv_ps(reg_0, _mm256_loadu_ps(&p_rg[i + 16]), _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i + 16]), reg_max, _CMP_LE_OS), _mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i + 16]), reg_min, _CMP_GE_OS)))));
					_mm256_storeu_ps(&p_tg[i + 24], _mm256_add_ps(_mm256_loadu_ps(&p_tg[i + 24]), _mm256_blendv_ps(reg_0, _mm256_loadu_ps(&p_rg[i + 24]), _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i + 24]), reg_max, _CMP_LE_OS), _mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i + 24]), reg_min, _CMP_GE_OS)))));
				}

				for (; i + 8 <= n; i += 8)
				{
					_mm256_storeu_ps(&p_tg[i], _mm256_add_ps(_mm256_loadu_ps(&p_tg[i]), _mm256_blendv_ps(reg_0, _mm256_loadu_ps(&p_rg[i]), _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i]), reg_max, _CMP_LE_OS), _mm256_cmp_ps(_mm256_loadu_ps(&p_tv[i]), reg_min, _CMP_GE_OS)))));
				}

				for (; i < n; ++i)
				{
					if (p_tv[i] >= min && p_tv[i] <= max)
					{
						p_tg[i] += p_rg[i];
					}
				}
			};
	}

	return result;
}

std::shared_ptr<Tensor> Tensor::get_dense_dropout_mask(const std::vector<int>& dims, float dropout)
{
	// Don't apply dropout if in inference mode
	if (inference) return std::make_shared<Tensor>(1.0f, dims, false);

	const float scale = 1.0f / (1.0f - dropout);
	std::shared_ptr<Tensor> mask = std::make_shared<Tensor>(scale, dims, false);

	// Randomly drop parameters based on dropout rate
	const int element_count = mask->element_count();
	for (int i = 0; i < element_count; ++i)
	{
		float rand = MathUtils::get_random_float();
		if (rand < dropout) mask->_data[i] = 0.0f;
	}

	return mask;
}

std::shared_ptr<Tensor> Tensor::get_spatial_dropout_mask(const std::vector<int>& dims, float dropout)
{
	// Don't apply dropout if in inference mode
	if (inference) return std::make_shared<Tensor>(1.0f, dims, false);

	const float scale = 1.0f / (1.0f - dropout);
	std::shared_ptr<Tensor> mask = std::make_shared<Tensor>(scale, dims, false);

	const int batches = dims[0];
	const int batch_size = mask->element_count() / batches;
	const int channels = dims.back();
	const int spatial_size = batch_size / channels;

	thread_local AlignedFloatVector channel_vals;
	channel_vals.resize(channels);

	// Randomly drop channels based on dropout rate
	for (int b = 0; b < batches; ++b)
	{
		int batch_offset = b * batch_size;

		// Randomly select channel indices to drop for the current batch based on dropout rate
		for (int c = 0; c < channels; ++c)
		{
			float rand = MathUtils::get_random_float();
			if (rand < dropout) channel_vals[c] = 0.0f;
			else channel_vals[c] = scale;
		}

		// Drop selected channel indices for each spatial position in the current batch
		for (int s = 0; s < spatial_size; ++s)
		{
			size_t spatial_offset = (size_t)batch_offset + ((size_t)s * (size_t)channels);

			for (int c = 0; c < channels; ++c)
			{
				mask->_data[spatial_offset + (size_t)c] = channel_vals[c];
			}
		}
	}

	return mask;
}