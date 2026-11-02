using NNNCSharp.Components.Autodiff;
using NNNCSharp.Components.Interop;
using NNNCSharp.Components.Models.Layers;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NNNCSharp.Components.Models
{
    /// <summary>
    /// Neural network model class.
    /// </summary>
    public class Model : IDisposable
    {
        // Externally accessible properties
        /// <summary>
        /// Hidden layers and output layer of the model.
        /// </summary>
        public Layer[] Layers { get; private set; }
        /// <summary>
        /// List of all layer parameter tensors.
        /// </summary>
        public List<Tensor> Parameters
        {
            get
            {
                _parameters ??= GetParameters().ToList(); // initialize internal property if not yet initialized
                return _parameters;
            }
        }
        /// <summary>
        /// Number of parameter tensors across all layers.
        /// </summary>
        public int ParameterCount => Parameters.Count;

        // Internal properties
        /// <summary>
        /// Internal list of all layer parameters.
        /// </summary>
        List<Tensor>? _parameters;

        /// <summary>
        /// Initializes a new model with the given layers.
        /// </summary>
        /// <param name="layers">List of hidden and output layers.</param>
        public Model(Layer[] layers)
        {
            Layers = layers;
        }

        /// <summary>
        /// Initializes a new model with the given layers and initializes parameters for the given input format.
        /// </summary>
        /// <param name="layers">List of hidden and output layers.</param>
        /// <param name="inputFormat">Tensor representing the expected input format.</param>
        public Model(Layer[] layers, Tensor inputFormat)
        {
            Layers = layers;
            SetUpLayers(inputFormat);
        }

        /// <summary>
        /// Initializes layer parameters to support the given input format.
        /// </summary>
        /// <param name="inputFormat">Tensor representing the expected input format.</param>
        void SetUpLayers(Tensor inputFormat)
        {
            var format = inputFormat.Copy();

            // Initialize parameters of each layer
            foreach (var layer in Layers)
            {
                layer.SetUpLayer(format);
                format = layer.OutputFormat; // every subsequent layer receives output dimensions of the previous layer
            }
        }

        /// <summary>
        /// Sends the input forward through the neural network while building autograd graph.
        /// </summary>
        /// <param name="input">Input tensor to be processed.</param>
        /// <returns>Tensor containing the model's predicted outputs.</returns>
        public Tensor Forward(Tensor input)
        {
            Tensor.BeginForward();
            var output = input;
            foreach (var layer in Layers)
            {
                output = layer.Forward(output);
            }
            return output;
        }

        /// <summary>
        /// Sends the input forward through the neural network without building an autograd graph.
        /// </summary>
        /// <param name="input">Input tensor to be processed.</param>
        /// <returns>Tensor containing the model's predicted outputs.</returns>
        public Tensor Predict(Tensor input)
        {
            bool prev = Tensor.Inference;
            Tensor.Inference = true;
            try
            {
                var output = Forward(input);
                return output;
            }
            finally
            {
                Tensor.Inference = prev;
            }
        }

        /// <summary>
        /// Gets all of the parameters in the model's hidden layers and output layer.
        /// </summary>
        /// <returns>IEnumerable containing all parameter tensors.</returns>
        public IEnumerable<Tensor> GetParameters()
        {
            foreach (var layer in Layers)
            {
                foreach (var param in layer.GetParameters())
                {
                    yield return param;
                }
            }
        }

        /// <summary>
        /// Clips all of the model's parameters if necessary.
        /// </summary>
        /// <param name="maxNorm">Maximum total magnitude of gradients without clipping.</param>
        internal void ClipGradients(float maxNorm)
        {
            var handles = Parameters.Select(p => p.Handle).ToArray();
            NativeMethods.models_clip_gradients(handles, handles.Length, maxNorm);
            foreach (var param in Parameters) GC.KeepAlive(param);
        }

        /// <summary>
        /// Gets the total number of parameter values across all layers.
        /// </summary>
        /// <returns>Total number of parameter values.</returns>
        public ulong GetTotalParameterSize()
        {
            ulong paramSize = 0;
            foreach (var param in Parameters)
            {
                paramSize += (ulong)param.ElementCount;
            }
            return paramSize;
        }

        /// <summary>
        /// Creates an identical deep copy of the model.
        /// </summary>
        /// <returns>New model instance with identical layers and parameters.</returns>
        public Model Copy()
        {
            var layers = new Layer[Layers.Length];

            for (int i = 0; i < Layers.Length; i++)
            {
                layers[i] = Layers[i].Copy();
            }

            return new(layers);
        }

        /// <summary>
        /// Releases all native C++ memory used by the instance.
        /// </summary>
        public void Dispose() // release native C++ memory used by each layer
        {
            foreach (var layer in Layers) layer.Dispose();
        }
    }
}
