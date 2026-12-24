using NNNCSharp.Components.Autodiff;
using NNNCSharp.Components.Buffers;
using NNNCSharp.Components.Costs;
using NNNCSharp.Components.DQNEnvironments;
using NNNCSharp.Components.Episodes;
using NNNCSharp.Components.Interop;
using NNNCSharp.Components.Models;
using NNNCSharp.Components.Optimizers;
using NNNCSharp.Components.Utilities;
using NNNCSharp.Components.Utilities.SaveSystem;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

namespace NNNCSharp.Components.Trainers
{
    /// <summary>
    /// Deep Q-Network (DQN) trainer class.
    /// </summary>
    public class DQNTrainer
    {
        // Agent and environment parameters
        /// <summary>
        /// Agent being trained.
        /// </summary>
        public Model Agent { get; private set; }
        /// <summary>
        /// Target prediction model.
        /// </summary>
        readonly Model TargetModel;
        /// <summary>
        /// Environment agent is being trained in.
        /// </summary>
        readonly DQNEnvironment Environment;
        /// <summary>
        /// Optimizer used to update parameters.
        /// </summary>
        readonly Optimizer Optimizer;
        /// <summary>
        /// Cost function used to calculate loss.
        /// </summary>
        readonly Cost Cost;

        // Experience buffer parameters
        /// <summary>
        /// Buffer containing past experiences.
        /// </summary>
        readonly ReplayBuffer ReplayBuffer;
        /// <summary>
        /// Minimum number of stored experiences to begin training.
        /// </summary>
        readonly int MinExperiences;
        /// <summary>
        /// Number of experiences in each training batch.
        /// </summary>
        readonly int BatchSize;

        // Training parameters
        /// <summary>
        /// Number of environment steps between DQN training passes.
        /// </summary>
        readonly int TrainEvery;
        /// <summary>
        /// Discount factor of future rewards.
        /// </summary>
        readonly float Discount;
        /// <summary>
        /// Current exploration rate of the agent.
        /// </summary>
        float Exploration;
        /// <summary>
        /// Per-episode exponential decay factor of the exploration rate.
        /// </summary>
        readonly float ExplorationDecay;
        /// <summary>
        /// Minimum exploration rate of the agent.
        /// </summary>
        readonly float MinExploration;
        /// <summary>
        /// Maximum magnitude of gradients without normalization.
        /// </summary>
        readonly float MaxNorm;
        /// <summary>
        /// Total number of times the agent's parameters have been optimized.
        /// </summary>
        int optimizerSteps = 0;
        /// <summary>
        /// Target model parameter update factor.
        /// </summary>
        readonly float Tau;
        /// <summary>
        /// Precalculated 1 - tau value.
        /// </summary>
        readonly float OneMinusTau;

        // Self-play parameters
        /// <summary>
        /// Whether the training environment requires self-play.
        /// </summary>
        readonly bool SelfPlay;
        /// <summary>
        /// Buffer storing frozen opponents for self-play.
        /// </summary>
        readonly FIFOBuffer<Model> AgentBuffer;
        /// <summary>
        /// Number of episodes between opponent agents being frozen and stored for self-play.
        /// </summary>
        readonly int OpponentCopyRate;
        /// <summary>
        /// Minimum number of episodes with a randomly acting opponent for self-play.
        /// </summary>
        readonly int MinRandomOppEpisodes;

        // Utilities
        /// <summary>
        /// Trainer's Random instance.
        /// </summary>
        readonly Random Random = new();
        /// <summary>
        /// Total loss accumulated during the episode.
        /// </summary>
        float totalLoss = 0.0f;
        /// <summary>
        /// Whether an agent is currently being trained.
        /// </summary>
        bool Training = false;

        // Persistent training buffers
        /// <summary>
        /// Persistent buffer for each training batch of current states.
        /// </summary>
        Tensor? _currentBatch;
        /// <summary>
        /// Persistent buffer for each training batch of next states.
        /// </summary>
        Tensor? _nextBatch;
        /// <summary>
        /// Persistent buffer for next states during future value prediction.
        /// </summary>
        Tensor? _nextState;
        /// <summary>
        /// Persistent buffer for target Q-Values during training.
        /// </summary>
        Tensor? _targetQs;

        /// <summary>
        /// Creates a new DQN Trainer instance.
        /// </summary>
        /// <param name="agent">DQN agent to be trained.</param>
        /// <param name="environment">Environment to train in.</param>
        /// <param name="optimizer">Optimizer to use for parameter updates.</param>
        /// <param name="cost">Cost function to use for loss calculation.</param>
        /// <param name="discount">Discount factor for future rewards.</param>
        /// <param name="exploration">Initial exploration rate of the agent.</param>
        /// <param name="explorationDecay">Per-episode exponential decay factor of exploration rate.</param>
        /// <param name="minExploration">Minimum exploration rate of the agent.</param>
        /// <param name="replayBufferSize">Size of the experience replay buffer.</param>
        /// <param name="batchSize">Number of experiences in each training batch.</param>
        /// <param name="agentBufferSize">Size of the opponent agent buffer for self-play environments.</param>
        /// <param name="opponentCopyRate">Number of episodes between opponent agents being frozen for self-play environments.</param>
        /// <param name="minRandomOpponentEpisodes">Minimum number of episodes with a randomly acting opponent for self-play environments.</param>
        /// <param name="tau">Target model parameter update factor.</param>
        /// <param name="maxGradNorm">Maximum total magnitude of gradients without normalization.</param>
        /// <param name="minExperiences">Minimum number of experiences before training can begin.</param>
        public DQNTrainer(Model agent, DQNEnvironment environment, Optimizer optimizer, Cost cost, int trainEvery = 4,
        float discount = 0.995f, float exploration = 1.0f, float explorationDecay = 0.99f, float minExploration = 0.01f,
        int replayBufferSize = 10000, int batchSize = 64, int agentBufferSize = 5, int opponentCopyRate = 100,
        int minRandomOpponentEpisodes = 200, float tau = 0.005f, float maxGradNorm = 1.0f, int minExperiences = 1000)
        {
            Agent = agent;
            TargetModel = agent.Copy();
            Environment = environment;
            SelfPlay = environment is ISelfPlay;
            Optimizer = optimizer;
            Cost = cost;
            TrainEvery = trainEvery;
            Discount = discount;
            Exploration = exploration;
            ExplorationDecay = explorationDecay;
            MinExploration = minExploration;
            ReplayBuffer = new(replayBufferSize);
            BatchSize = batchSize;
            AgentBuffer = new(agentBufferSize);
            OpponentCopyRate = opponentCopyRate;
            MinRandomOppEpisodes = minRandomOpponentEpisodes;
            Tau = tau;
            OneMinusTau = 1.0f - tau;
            MaxNorm = maxGradNorm;
            MinExperiences = minExperiences;
        }

        ~DQNTrainer() // release all native C++ memory used by the trainer
        {
            _currentBatch?.Dispose();
            _nextBatch?.Dispose();
            _nextState?.Dispose();
            _targetQs?.Dispose();
            TargetModel.Dispose();
        }

        /// <summary>
        /// Trains the agent for a given number of episodes.
        /// </summary>
        /// <param name="episodeBuffer">Buffer in which to store episodes for reviewing.</param>
        /// <param name="episodes">Number of episodes to train for.</param>
        /// <param name="testEvery">How many episodes to run between performance tests.</param>
        /// <param name="testEpisodes">How many episodes to run per performance test.</param>
        /// <param name="saveTo">File to save intermediate agents to.</param>
        public void Train(ref FIFOBuffer<Episode>? episodeBuffer, int episodes = 1000, int testEvery = 100, int testEpisodes = 5000, string? saveTo = null)
        {
            Training = true;

            List<Experience> episodeExperiences = new();
            Tensor state; // normalized state
            Tensor? pendingState = null; // normalized state pending to be committed (self-play only)
            Tensor trueState; // unnormalized state
            Tensor trueNextState; // unnormalized next state
            bool done;
            bool learnerTurn;
            int action;
            int pendingAction = 0; // action pending to be committed (self-play only)
            float reward;
            float pendingReward = 0.0f; // reward pending to be committed (self-play only)
            float totalReward;
            int step;
            int trainSteps;
            Tensor nextState;
            TimeSpan avgElapsed = new(0);
            Stopwatch totalStopwatch = new();
            Stopwatch stopwatch = new();
            totalStopwatch.Start();
            stopwatch.Start();

            // Test initial agent performance
            NNNLog.WriteLine("\nEvaluating initial agent performance...");
            var bestAgent = Agent.Copy();
            float bestScore = Environment.TestTrainingProgress(Agent, testEpisodes);
            if (!Training)
            {
                FinalizeTraining(bestAgent);
                return;
            }

            state = Environment.GetNormalizedState();
            for (int e = 0; e < episodes; e++)
            {
                if (!Training)
                {
                    state.Dispose();
                    FinalizeTraining(bestAgent);
                    return;
                }

                // Freeze new opponent agent for self-play every OpponentCopyRate episodes
                if (SelfPlay && ((e + 1) >= MinRandomOppEpisodes) && ((e + 1) % OpponentCopyRate == 0)) AgentBuffer.Add(Agent.Copy());

                totalLoss = 0.0f;

                if (episodeBuffer is null)
                {
                    foreach (var experience in episodeExperiences) experience.Dispose();
                }
                episodeExperiences.Clear();

                state.Dispose();
                Environment.Reset();
                state = Environment.GetNormalizedState();

                // Run full episode until it has finished
                done = false;
                step = 0;
                trainSteps = 0;
                totalReward = 0;
                while (!done)
                {
                    if (!Training)
                    {
                        state.Dispose();
                        FinalizeTraining(bestAgent);
                        return;
                    }

                    step++;
                    trueState = Environment.GetState();
                    learnerTurn = Environment is not ISelfPlay sp || sp.AgentTurn; // agent acts on every step unless in self-play
                    action = PickNextAction(state);

                    if (SelfPlay && learnerTurn) // deferred committing of experiences for self-play
                    {
                        (reward, nextState, done) = Environment.Step(action, step);
                        totalReward += reward;

                        if (done) // commit experience immediately - training episode ended
                        {
                            ReplayBuffer.Add(new(state, action, reward, nextState, done));
                            pendingState?.Dispose();
                            pendingState = null;
                        }
                        else // defer committing experience until end of opponent's turn
                        {
                            pendingState = state.Copy();
                            pendingAction = action;
                            pendingReward = reward;
                        }
                    }
                    else if (SelfPlay) // perform opponent step
                    {
                        (reward, nextState, done) = Environment.Step(action, step);

                        if (pendingState is not null) // commit deferred learner agent experience
                        {
                            var spEnv = Environment as ISelfPlay;
                            float commitReward = done ? (spEnv!.Won ? -reward : reward) : pendingReward;
                            ReplayBuffer.Add(new(pendingState, pendingAction, commitReward, nextState, done));
                            pendingState.Dispose();
                            pendingState = null;
                        }
                    }
                    else // standard committing of every experience
                    {
                        (reward, nextState, done) = Environment.Step(action, step);
                        totalReward += reward;
                        ReplayBuffer.Add(new(state, action, reward, nextState, done));
                    }

                    trueNextState = Environment.GetState();
                    episodeExperiences.Add(new(trueState, action, reward, trueNextState, done));

                    // Release native C++ memory used by unnormalized state allocations
                    trueNextState.Dispose();
                    trueState.Dispose();

                    if ((step - 1) % TrainEvery == 0)
                    {
                        TrainNetwork();
                        trainSteps++;
                    }

                    state.Dispose();
                    state = nextState;
                }

                episodeBuffer?.Add(new(episodeExperiences));

                if (ReplayBuffer.Count >= MinExperiences) Exploration = Math.Max(Exploration * ExplorationDecay, MinExploration); // exponentially decay exploration rate

                // Calculate diagnostic data
                var elapsed = stopwatch.Elapsed;
                avgElapsed += (elapsed - avgElapsed) / (e + 1);

                // Log episode diagnostics in the console
                if ((e + 1) % testEvery == 0 || (e + 1) == episodes)
                {
                    var eta = avgElapsed * (episodes - e - 1);
                    NNNLog.WriteLine($"\n\nEpisodes completed: {e + 1}/{episodes}");
                    NNNLog.WriteLine($"Total reward for last episode: {totalReward:F2}");
                    NNNLog.WriteLine($"Average loss for last episode: {(totalLoss / trainSteps):F3}");
                    NNNLog.WriteLine($"Exploration rate: {Exploration:F2}");
                    NNNLog.WriteLine($"Experience count: {ReplayBuffer.Count}");
                    if (Environment is ISelfPlay selfPlayEnv)
                    {
                        NNNLog.WriteLine("Opponent agent for last episode: " + ((selfPlayEnv.OpponentIndex < selfPlayEnv.OpponentCount) ?
                            $"{selfPlayEnv.OpponentIndex + 1}/{selfPlayEnv.OpponentCount}" : "Random"));
                    }
                    NNNLog.WriteLine($"Final state of last episode:");
                    if (episodeBuffer is not null) Environment.Render(episodeBuffer[^1], step + 1);
                    NNNLog.WriteLine($"\nEnded on step: {step}");
                    NNNLog.WriteLine($"Episode duration: {MathUtils.RoundToMS(elapsed):g}");
                    NNNLog.WriteLine($"\nAverage time per episode: {MathUtils.RoundToMS(avgElapsed)}");
                    NNNLog.WriteLine($"Estimated time remaining: {MathUtils.RoundToMS(eta)}");
                    NNNLog.WriteLine($"\nEvaluating agent performance...");

                    if (!Training)
                    {
                        FinalizeTraining(bestAgent);
                        return;
                    }

                    float score = Environment.TestTrainingProgress(Agent, testEpisodes);
                    if (score >= bestScore)
                    {
                        bestAgent.Dispose(); // release native C++ memory used by previous best agent allocation
                        bestAgent = Agent.Copy();
                        bestScore = score;
                    }

                    if (!Training)
                    {
                        FinalizeTraining(bestAgent);
                        return;
                    }

                    if (saveTo != null) Saver.SaveModel(bestAgent, saveTo);
                }
                stopwatch.Restart();
            }

            FinalizeTraining(bestAgent);
            totalStopwatch.Stop();
            NNNLog.WriteLine($"Total Training Duration: {MathUtils.RoundToMS(totalStopwatch.Elapsed):g}");
        }

        /// <summary>
        /// Terminates the current training session.
        /// </summary>
        public void StopTraining() => Training = false;

        /// <summary>
        /// Finalizes the current training session.
        /// </summary>
        /// <param name="bestAgent">Best-performing agent cached during training.</param>
        void FinalizeTraining(Model bestAgent)
        {
            Agent.Dispose();
            Agent = bestAgent;
        }

        /// <summary>
        /// Picks the next action to be taken.
        /// </summary>
        /// <param name="state">Tensor representing the environment's current state.</param>
        /// <returns>Index of the action to be taken.</returns>
        int PickNextAction(Tensor state)
        {
            if (Environment is ISelfPlay selfPlayEnv && !selfPlayEnv.AgentTurn)
            {
                return PickOpponentAction();
            }
            else
            {
                return PickAgentAction(state);
            }
        }

        /// <summary>
        /// Picks the next action to be taken by the agent.
        /// </summary>
        /// <param name="state">Tensor representing the environment's current state.</param>
        /// <returns>Index of the action to be taken.</returns>
        int PickAgentAction(Tensor state)
        {
            if ((float)Random.NextDouble() < Exploration) // pick random action for exploration
            {
                return Environment.PickRandomAction();
            }
            else // pick action based on predicted Q-Values
            {
                // Release all native C++ memory used by intermediate tensor instances via 'using'
                // (intermediate tensor instances are kept alive by native C++ autograd graph until no longer needed)
                using var wrapped = Tensor.WrapBatch(state);
                using var predicted = Agent.Predict(wrapped);
                return Environment.PickAgentAction(predicted);
            }
        }

        /// <summary>
        /// Picks the next action to be taken by the opponent in self-play.
        /// </summary>
        /// <returns>Index of the action to be taken.</returns>
        /// <exception cref="Exception">Training environment is not self-play.</exception>
        int PickOpponentAction()
        {
            if (Environment is ISelfPlay selfPlayEnv)
            {
                return selfPlayEnv.PickOpponentAction(AgentBuffer);
            }
            else throw new Exception("Environment not self-play");
        }

        /// <summary>
        /// Trains the agent using a batch of stored experiences.
        /// </summary>
        void TrainNetwork()
        {
            if (ReplayBuffer.Count < MinExperiences) return; // skip training until minimum number of experiences are stored

            var (batch, indices, weights) = ReplayBuffer.GetBatch(BatchSize);

            // Initialize persistent buffers if not yet initialized
            if (_currentBatch is null || _nextBatch is null)
            {
                var stateDims = batch[0].State.Dimensions;
                var batchDims = new int[stateDims.Length + 1];
                batchDims[0] = BatchSize;
                stateDims.CopyTo(batchDims.AsSpan(1));
                _currentBatch = new(batchDims);
                _nextBatch = new(batchDims);
            }

            // Copy current training batch into batch buffers
            int stateSize = Environment.StateSize;
            int batchOffset;
            for (int b = 0; b < BatchSize; b++)
            {
                batchOffset = b * stateSize;
                batch[b].State.Data[0..stateSize].CopyTo(_currentBatch.Data.Slice(batchOffset, stateSize));
                batch[b].NextState.Data[0..stateSize].CopyTo(_nextBatch.Data.Slice(batchOffset, stateSize));
            }

            // Predict future values of actions
            Tensor nextAgentQs, nextTargetQs, targetQs, predictedQs, loss;

            // Release all native C++ memory used by intermediate tensor instances via 'using'
            // (intermediate tensor instances are kept alive by native C++ autograd graph until no longer needed)
            using (var nextAgentQsRaw = Agent.Predict(_nextBatch)) // select actions for experience's next states
            using (var nextTargetQsRaw = TargetModel.Predict(_nextBatch)) // predict Q-Values of actions
            {
                nextAgentQs = nextAgentQsRaw.Copy();
                nextAgentQs.RequiresGrad = false;
                nextTargetQs = nextTargetQsRaw.Copy();
                nextTargetQs.RequiresGrad = false;
            }

            using (nextAgentQs)
            using (nextTargetQs)
            {
                targetQs = MaskQValuesDouble(nextAgentQs, nextTargetQs, batch);
            }

            // Predict Q-Values of actions in the batch
            using (var predictions = Agent.Forward(_currentBatch)) // predicted after next states to avoid overwriting autograd graph
            {
                predictedQs = Tensor.MaskActions(predictions, batch);
            }

            // Calculate the agent's loss and new priorities of each experience
            using (predictedQs)
            {
                var lossResult = Cost.CalculateCostWithPriority(predictedQs, targetQs, weights);
                ReplayBuffer.UpdatePriorities(indices, lossResult.Priorities);

                using (lossResult.Losses)
                {
                    loss = Tensor.Mean(lossResult.Losses);
                }
            }

            // Calculate parameter gradients
            using (loss)
            {
                totalLoss += loss[0];
                loss.Backward();
            }
            Agent.ClipGradients(MaxNorm);

            // Update parameters based on gradients
            for (int i = 0; i < Agent.ParameterCount; i++)
            {
                Optimizer.Step(Agent.Parameters[i], optimizerSteps);
            }

            // Gradually update target model parameters
            var handlesAgent = Agent.Parameters.Select(p => p.Handle).ToArray();
            var handlesTarget = TargetModel.Parameters.Select(p => p.Handle).ToArray();
            NativeMethods.models_soft_update(handlesAgent, handlesTarget, handlesAgent.Length, Tau, OneMinusTau);

            optimizerSteps++;
        }

        /// <summary>
        /// Masks Q-Values based on agent's selected action and calculates target Q-Values using the Bellman equation.
        /// </summary>
        /// <param name="agentQValues">Q-Values predicted by the agent used for action select.</param>
        /// <param name="targetQValues">Q-Values predicted by the target model for target Q-Values calculation.</param>
        /// <param name="batch">Experience batch corresponding to the given Q-Values.</param>
        /// <returns>Target Q-Values for each experience in the batch.</returns>
        Tensor MaskQValuesDouble(Tensor agentQValues, Tensor targetQValues, List<Experience> batch)
        {
            // Initialize persistent buffers if not yet initialized
            _targetQs ??= new(new int[] { BatchSize, 1 });
            _nextState ??= new(batch[0].NextState.Dimensions.ToArray());

            // Ensure persistent buffers do not store unnecessary graphs
            _targetQs.ClearGraph();
            _nextState.ClearGraph();

            int actionCount = agentQValues.Dimensions[^1];
            int stateSize = Environment.StateSize;

            // Calculate target Q-Value for each experience in the batch using the Bellman equation -> Q(s, a) = R(s) + γ * maxQ(s', a')
            for (int i = 0; i < BatchSize; i++)
            {
                float qTarget = batch[i].Reward; // add immediate reward of the action

                // Calculate predicted future value of the action
                if (!batch[i].Done)
                {
                    _nextBatch!.Data.Slice(i * stateSize, stateSize).CopyTo(_nextState.Data[0..stateSize]); // update the next state buffer with relevant data from the next batch buffer

                    // Find the best valid action predicted by the agent for the next state
                    int bestAction = -1;
                    float bestQ = float.MinValue;
                    for (int a = 0; a < actionCount; a++)
                    {
                        if (!Environment.ValidAction(a, _nextState)) continue;
                        float q = agentQValues[i * actionCount + a];
                        if (q > bestQ)
                        {
                            bestQ = q;
                            bestAction = a;
                        }
                    }

                    if (bestAction != -1)
                    {
                        float evalQ = targetQValues[i * actionCount + bestAction]; // get future value predicted by target model
                        qTarget += Discount * evalQ; // add future value to the target Q-Value using the Bellman equation
                    }
                }

                _targetQs[i] = qTarget;
            }

            return _targetQs;
        }
    }
}
