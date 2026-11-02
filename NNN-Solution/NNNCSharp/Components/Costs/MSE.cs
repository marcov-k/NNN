using NNNCSharp.Components.Autodiff;

namespace NNNCSharp.Components.Costs
{
    /// <summary>
    /// Mean Squared Error cost function.
    /// </summary>
    public class MSE : Cost
    {
        public override Tensor CalculateCost(Tensor predictions, Tensor target)
        {
            using var perSampleCost = CalculatePerSampleCost(predictions, target);
            return Tensor.Mean(perSampleCost);
        }

        public override Tensor CalculatePerSampleCost(Tensor predictions, Tensor target)
        {
            return Tensor.MSE(predictions, target);
        }
    }
}
