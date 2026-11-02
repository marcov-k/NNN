using NNNCSharp.Components.Autodiff;
using NNNCSharp.Components.Episodes;
using NNNCSharp.Components.Models;
using NNNCSharp.Components.Utilities;
using NNNCSharp.Components.Utilities.Exceptions;
using NNNCSharp.Components.Utilities.SaveSystem;
using static NNNCSharp.Components.Utilities.UIUtils;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace NNNCSharp.Components.DQNEnvironments
{
    /// <summary>
    /// Tic-Tac-Toe game environment.
    /// </summary>
    public class TicTacToe : DQNEnvironment, ISelfPlay
    {
        // Base Environment API overrides
        public override Tensor StateFormat => _stateFormat;
        readonly Tensor _stateFormat = new(new int[] { 1, 10 }); // encodes state of all 9 board positions + current player to move
        public override int ActionCount => 9; // agent can select one of the 9 board positions
        public override string EnvironmentName => "Tic-Tac-Toe";

        // Self-play interface API overrides
        public bool Won { get; set; } = false;
        public bool AgentTurn { get; set; } = true;
        public int OpponentCount { get; set; }
        public int OpponentIndex { get; set; }

        // Internal board representation
        /// <summary>
        /// State encoding the positions of the board and current player to move.
        /// </summary>
        readonly Tensor State = new(new int[] { 10 }); // positions index 0-8, index 9 - current player to move: 1 -> X, 0 -> empty, -1 -> O
        /// <summary>
        /// Array of all possible winning position index combinations.
        /// </summary>
        static readonly int[][] WinOrients = new int[][] { new int[] { 0, 1, 2 }, new int[] { 3, 4, 5 }, new int[] { 6, 7, 8 },
        new int[] { 0, 3, 6 }, new int[] { 1, 4, 7 }, new int[] { 2, 5, 8 }, new int[] { 0, 4, 8 }, new int[] { 2, 4, 6 } };

        // Training parameters
        /// <summary>
        /// Maximum number of steps the agent can take during an episode.
        /// </summary>
        readonly int MaxSteps = 9; // at most 9 turns can happen in one game of Tic-Tac-Toe
        /// <summary>
        /// Base reward for a winning action.
        /// </summary>
        const float WinRewardBase = 2.0f;
        /// <summary>
        /// Base reward for an action which prevents the opponent from winning.
        /// </summary>
        const float BlockRewardBase = 0.8f;
        /// <summary>
        /// Base reward for an action which ties the game - optimal outcome if both players play optimally.
        /// </summary>
        const float DrawRewardBase = 0.15f;
        /// <summary>
        /// Penalty for actions which disadvantage the agent.
        /// </summary>
        const float Penalty = 0.0f;

        // Utilities
        /// <summary>
        /// Environment's Random instance.
        /// </summary>
        public Random Random { get; init; } = new();

        // Demo
        /// <summary>
        /// Name of the file containing the demonstration agent for the environment.
        /// </summary>
        const string DemoFileName = "tictactoedemo";

        /// <summary>
        /// Creates a new TicTacToe environment instance.
        /// </summary>
        public TicTacToe() { }

        ~TicTacToe() // release native C++ memory used by the environment's state
        {
            State.Dispose();
            _stateFormat.Dispose();
        }

        // Base Environment API overrides

        public override Tensor GetNormalizedState()
        {
            return GetState(); // no normalization necessary - all values already between -1 and 1
        }

        public override Tensor GetState()
        {
            return State.Copy();
        }

        public override void Reset()
        {
            Won = false;
            AgentTurn = Random.Next(2) == 1; // randomly pick agent to play X or O
            (this as ISelfPlay).UpdateOpponentIndex(); // select a new opponent agent for the next episode

            // Reset all positions to empty
            for (int i = 0; i < State.ElementCount - 1; i++)
            {
                State[i] = 0.0f;
            }
            State[9] = 1.0f; // set player to move to X
        }

        public override int PickAgentAction(Tensor qValues, Tensor? state = null)
        {
            state ??= State; // assume current environment state if no state is given

            // Find valid action with highest Q-Value
            int action = Tensor.ArgMax(qValues);
            while (!ValidAction(action, state) && !BoardFilled(state))
            {
                qValues[action] = float.MinValue;
                action = Tensor.ArgMax(qValues);
            }
            return action;
        }

        public override int PickRandomAction()
        {
            // Find indices of all empty positions
            List<int> validActions = new();
            for (int i = 0; i < State.ElementCount - 1; i++)
            {
                if (State[i] == 0.0) validActions.Add(i);
            }
            return validActions[Random.Next(validActions.Count)]; // select a random empty position
        }

        public override bool ValidAction(int action, Tensor? state = null)
        {
            state ??= State; // assume current environment state if no state is given
            return (action != state.ElementCount - 1) && (state[action] == 0.0); // ensure action index is within valid range and the position at the action index is empty
        }

        public override (float reward, Tensor nextState, bool done) Step(int action, int steps)
        {
            if (!ValidAction(action)) throw new ArgumentException("Invalid Action"); // ensure action being taken is valid

            State[action] = State[9] == 1.0f ? 1.0f : -1.0f; // fill position at the action index with current player's encoding
            float reward;
            (reward, Won) = EvaluateAction(action); // evaluate the reward of the action

            // Flip current player
            AgentTurn = !AgentTurn;
            State[9] *= -1.0f;

            var nextState = GetNormalizedState();

            bool done = Won || BoardFilled() || steps >= MaxSteps;

            return (reward, nextState, done);
        }

        public override float TestTrainingProgress(Model agent, int testEpisodes)
        {
            int wins = 0;
            int ties = 0;
            for (int e = 0; e < testEpisodes; e++)
            {
                var (won, tied) = PlayRandom(agent);
                if (won) wins++;
                else if (tied) ties++;
            }

            float winPercent = ((float)wins / testEpisodes) * 100.0f;
            float tiePercent = ((float)ties / testEpisodes) * 100.0f;
            NNNLog.WriteLine($"Win percentage vs randomly-acting opponent: {winPercent:F2}");
            NNNLog.WriteLine($"Tie percentage vs randomly-acting opponent: {tiePercent:F2}");
            NNNLog.WriteLine($"Win + tie percentage vs randomly-acting opponent: {(winPercent + tiePercent):F2}");
            return 2.0f * winPercent + tiePercent;
        }

        public override void Render(Episode episode, int step)
        {
            // Extract the state at the given step from the episode
            step = Math.Clamp(step, 0, episode.Experiences.Count);
            var exp = step == episode.Experiences.Count ? episode.Experiences[step - 1] : episode.Experiences[step];
            var state = exp.NextState;
            int action = step > 0 ? episode.Experiences[step - 1].Action : -1;
            float reward = step > 0 ? episode.Experiences[step - 1].Reward : 0.0f;

            DrawState(state);

            NNNLog.WriteLine($"\n\nPosition Taken: {action}, Reward: {reward}");
        }

        public override void PlayDemo()
        {
            ShowDemoInstructions();
            try
            {
                var agent = Saver.LoadModel(DemoFileName);
                Play(agent);
            }
            catch (FileNotFoundException e)
            {
                NNNLog.WriteLine($"Could not load model: {e.Message}");
                NNNLog.WriteLine("\nPress any key to continue...");
                Console.ReadKey();
            }
            catch (InvalidFileFormatException e)
            {
                NNNLog.WriteLine($"Could not load model: {e.Message}");
                NNNLog.WriteLine("\nPress any key to continue...");
                Console.ReadKey();
            }
        }

        // Additional self-play interface API overrides

        public int GetAgentAction(Model agent, Tensor? state = null)
        {
            state ??= State; // assume current environment state if no state is given

            // Release all native C++ memory used by intermediate tensor instances via 'using'
            using var wrapped = Tensor.WrapBatch(state);
            using var predicted = agent.Predict(wrapped);
            return PickAgentAction(predicted, state);
        }

        // Additional environment-specific functionality

        /// <summary>
        /// Evaluates the reward of the given action.
        /// </summary>
        /// <param name="action">Index of action which was taken.</param>
        /// <returns>Reward of the action and whether the episode has finished.</returns>
        (float reward, bool won) EvaluateAction(int action)
        {
            var relevantOrients = WinOrients.Where(o => o.Contains(action)).ToArray(); // find all winning orientations affected by the action

            // Extract position encoding values of all relevant winning orientations
            float[][] orientValues = new float[relevantOrients.Length][];
            for (int orient = 0; orient < relevantOrients.Length; orient++)
            {
                orientValues[orient] = new float[relevantOrients[orient].Length];
                for (int pos = 0; pos < relevantOrients[orient].Length; pos++)
                {
                    orientValues[orient][pos] = State[relevantOrients[orient][pos]];
                }
            }

            // Determine encoding values of current acting player and opponent
            float ownValue = State[9] == 1.0f ? 1.0f : -1.0f;
            float oppValue = -ownValue;

            var advantOrients = orientValues.Where(o => !o.Contains(oppValue)); // find all orientations where the acting player can win
            var blockOrients = orientValues.Where(o => o.Contains(oppValue) && !o.Contains(ownValue)); // find all orientations where the acting player blocked the opponent from winning
            var falseOrients = orientValues.Where(o => o.Contains(ownValue) && o.Contains(oppValue)); // find all orientations where the action had no impact

            bool boardFilled = BoardFilled();
            float reward = boardFilled ? 0.0f : Penalty * falseOrients.Count(); // add penalty per unimpactful orientations
            bool won = false;

            // Calculate reward for orientations where the acting player is closer to winning
            foreach (var orient in advantOrients)
            {
                int ownPositions = orient.Count(p => p == ownValue);
                reward += ownPositions switch
                {
                    2 => 0.1f * WinRewardBase, // small reward for filling 2/3 positions in the orientation
                    3 => WinRewardBase, // reward for winning the orientation
                    _ => 0.0f
                };
                won = won || ownPositions == 3; // track whether acting player has won
            }

            // Calculate reward for orientations where the acting player blocked the opponent from winning
            foreach (var orient in blockOrients)
            {
                int oppPositions = orient.Count(p => p == oppValue);
                reward += oppPositions == 2 ? BlockRewardBase : 0.0f;
            }

            reward += (boardFilled && !won) ? DrawRewardBase : 0.0f; // add reward if the game has ended with a draw

            return (reward, won);
        }

        /// <summary>
        /// Plays a game between the user and the given agent.
        /// </summary>
        /// <param name="agent">Agent for the user to play against.</param>
        public void Play(Model agent)
        {
            bool playing = true;
            while (playing)
            {
                Reset();
                bool playerTurn = Random.Next(2) == 0; // randomly select user to play X or O

                string winner = "Draw";

                bool done = false;
                while (!done)
                {
                    Console.Clear();
                    DrawState(State);

                    // Get the current acting player's action
                    int action = playerTurn ? GetPlayerAction() : GetAgentAction(agent);
                    if (action == -1) break;

                    State[action] = State[9] == 1.0f ? 1.0f : -1.0f; // update board encoding with acting player's action

                    // Check whether the acting player has won
                    if (CheckWin())
                    {
                        winner = State[9] == 1.0 ? "X" : "O";
                        break;
                    }

                    done = BoardFilled();

                    // Flip current acting player
                    State[9] *= -1.0f;
                    playerTurn = !playerTurn;
                }

                // Draw final board state
                Console.Clear();
                DrawState(State);
                NNNLog.WriteLine($"\n\nWinner: {winner}");

                playing = GetInput("Play again? y/n", new() { userInputs[UserInput.Yes], userInputs[UserInput.No] }) == userInputs[UserInput.Yes];
            }
        }

        /// <summary>
        /// Gets the action which the user has chosen to take.
        /// </summary>
        /// <returns>Index of the action taken by the user.</returns>
        int GetPlayerAction()
        {
            string input = string.Empty;
            NNNLog.WriteLine();
            while (input != "q")
            {
                NNNLog.WriteLine("\nEnter desired position:");
                input = Console.ReadLine().ToLowerInvariant();

                // Ensure input is a valid action index
                if (int.TryParse(input, out int action) && ValidAction(action)) return action;
                else if (input == "q") break;

                NNNLog.WriteLine("Invalid position...");
            }
            return -1;
        }

        /// <summary>
        /// Checks whether the board is completely filled.
        /// </summary>
        /// <param name="state">Optional tensor representing the state if context differs from the environment's current state.</param>
        /// <returns>Whether the board is completely filled.</returns>
        bool BoardFilled(Tensor? state = null)
        {
            state ??= State; // assume current environment state if no state is given
            foreach (var p in state.Data)
            {
                if (p == 0.0) return false;
            }
            return true;
        }

        /// <summary>
        /// Checks whether either player has won.
        /// </summary>
        /// <param name="state">Optional tensor representing the state if context differs from the environment's current state.</param>
        /// <returns>Whether either player has won.</returns>
        bool CheckWin(Tensor? state = null)
        {
            state ??= State; // assume current environment state if no state is given
            return WinOrients.Any(o => o.All(p => state[p] == (state[9] == 1.0 ? 1.0 : -1.0))); // check whether any winning orientation is fully filled with either player's encoding
        }

        /// <summary>
        /// Draws the given state to the console.
        /// </summary>
        /// <param name="state">Tensor representing the state to be drawn.</param>
        static void DrawState(Tensor state)
        {
            for (int i = 0; i < state.ElementCount - 1; i++) // ignore last state encoding (current acting player encoding)
            {
                if (i % 3 == 0) NNNLog.WriteLine(); // start a new row after every 3 columns

                // Fill the position based on its encoding
                string fill = state[i] switch
                {
                    1.0f => " X ",
                    -1.0f => " O ",
                    _ => "   "
                };
                NNNLog.Write(fill);
            }
        }

        /// <summary>
        /// Has the given agent play a game against a randomly-acting opponent.
        /// </summary>
        /// <param name="agent">Agent to use.</param>
        /// <returns>Whether the agent won or tied.</returns>
        internal (bool won, bool tied) PlayRandom(Model agent)
        {
            Reset();

            bool agentTurn = Random.Next(2) == 1;
            while (!CheckWin() && !BoardFilled())
            {
                int action = agentTurn ? GetAgentAction(agent) : PickRandomAction();

                State[action] = State[9] == 1.0f ? 1.0f : -1.0f;

                if (CheckWin()) return (agentTurn, false);
                if (BoardFilled()) return (false, true);

                State[9] *= -1.0f;
                agentTurn = !agentTurn;
            }

            return (false, !CheckWin() && BoardFilled());
        }

        static void ShowDemoInstructions()
        {
            NNNLog.WriteLine("Welcome to the Tic-Tac-Toe agent demonstration.");
            NNNLog.WriteLine("The agent contains a total of 329 neurons.");
            NNNLog.WriteLine("These are arranged in two layers of 128 neurons each, one layer of 64 neurons, and an output layer of 9 neurons - one for each position on the board.");
            NNNLog.WriteLine("The agent receives a total of 10 inputs, one encoding each position on the board and a tenth encoding whether X or O is to move.");
            NNNLog.WriteLine("This agent was trained over the course of 5,000 games of Tic-Tac-Toe.");
            NNNLog.WriteLine("During these games, it learned to play both X and O, and trained by playing against past versions of itself.");
            NNNLog.WriteLine("The positions on the game board are represented by the indices 0-8.");
            NNNLog.WriteLine("The indices increase across rows and then down columns, with position 0 being in the top left and position 8 in the bottom right.");
            NNNLog.WriteLine("When playing, simply select the position you would like to take.\n");
            NNNLog.WriteLine("Press any key to continue...");
            Console.ReadKey();
        }
    }
}
