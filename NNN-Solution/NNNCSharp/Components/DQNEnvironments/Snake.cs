using NNNCSharp.Components.Autodiff;
using NNNCSharp.Components.Episodes;
using NNNCSharp.Components.Models;
using NNNCSharp.Components.Utilities;
using NNNCSharp.Components.Utilities.Exceptions;
using NNNCSharp.Components.Utilities.SaveSystem;
using static NNNCSharp.Components.Utilities.UIUtils;
using System;
using System.Collections.Generic;
using System.Threading;
using System.IO;

namespace NNNCSharp.Components.DQNEnvironments
{
    /// <summary>
    /// Snake game environment.
    /// </summary>
    public class Snake : DQNEnvironment
    {
        // Base Environment API overrides
        public override Tensor StateFormat => _stateFormat;
        readonly Tensor _stateFormat; // 20 x 20 grid with one-hot encoding for contents of each cell and the direction each cell's content will move in
        public override int ActionCount => 3; // agent can move forward, left, or right
        public override string EnvironmentName => "Snake";

        // Internal game representation
        /// <summary>
        /// Dimensions of the environment's game grid.
        /// </summary>
        Int2 GridDims;
        /// <summary>
        /// Head node of the snake.
        /// </summary>
        SnakeNode SnakeHead = new(); // snake represented as a linked list
        /// <summary>
        /// Current length of the snake.
        /// </summary>
        int SnakeLength = 1;
        /// <summary>
        /// Current position of the apple.
        /// </summary>
        Int2 ApplePosition = new();

        // Training parameters
        /// <summary>
        /// Maximum steps an episode can last.
        /// </summary>
        const int MaxSteps = 10000;
        /// <summary>
        /// Steps since an apple was last eaten.
        /// </summary>
        int StepsWithoutApple = 0;
        /// <summary>
        /// Current maximum number of steps the agent can go without eating an apple.
        /// </summary>
        int MaxStepsWithoutApple = InitMaxStepsWithoutApple;
        /// <summary>
        /// Initial maximum number of steps the agent can go without eating an apple.
        /// </summary>
        const int InitMaxStepsWithoutApple = 200;
        /// <summary>
        /// Reward for eating an apple.
        /// </summary>
        const float AppleReward = 20.0f;
        /// <summary>
        /// Multiplier for the additional apple reward based on snake length.
        /// </summary>
        const float LengthRewardMult = 1.0f;
        /// <summary>
        /// Multiplier for the shaped distance to apple reward.
        /// </summary>
        const float DistRewardMult = 0.2f;
        /// <summary>
        /// Multiplier for the shaped reward based on number of reachable positions.
        /// </summary>
        const float ReachableRewardMult = 0.4f;
        /// <summary>
        /// Penalty for not reaching the next apple in time.
        /// </summary>
        const float TimeoutPenalty = -1.0f;
        /// <summary>
        /// Penalty for colliding with the border or snake body.
        /// </summary>
        const float CollisionPenalty = -5.0f;
        /// <summary>
        /// Penalty for each step taken.
        /// </summary>
        const float StepPenalty = -0.1f;

        // Utilities
        /// <summary>
        /// Environment's Random instance.
        /// </summary>
        readonly Random Random = new();
        /// <summary>
        /// Time per frame when showing the agent playing the game.
        /// </summary>
        const int FrameTime = 100; // in milliseconds
        /// <summary>
        /// Whether to draw individual frames while agent is playing.
        /// </summary>
        static bool DrawPlaying = true;

        // Demo
        /// <summary>
        /// Name of the file containing the demonstration agent for the environment.
        /// </summary>
        const string DemoFileName = "snakedemo";

        /// <summary>
        /// Encoding of agent's actions.
        /// </summary>
        enum Actions { Left, Forward, Right }

        /// <summary>
        /// Encoding of cardinal directions within the game's grid.
        /// </summary>
        enum Movements { Left, Up, Right, Down }

        /// <summary>
        /// Encoding of board elements in the state representation.
        /// </summary>
        struct BoardEncoding
        {
            public const float Empty = 0.0f;
            public const float Head = 1.0f;
            public const float Body = 2.0f;
            public const float Tail = 3.0f;
            public const float Apple = 4.0f;
        }

        /// <summary>
        /// One-hot encoding indices of board position data.
        /// </summary>
        enum BoardEncodingOneHot { Head, Body, Tail, Apple, Left, Up, Right, Down }

        /// <summary>
        /// Creates a new Snake environment instance.
        /// </summary>
        /// <param name="width">Width of the game's grid.</param>
        /// <param name="height">Height of the game's grid.</param>
        public Snake(int width = 20, int height = 20)
        {
            GridDims = new(width, height);
            _stateFormat = new(new int[] { 1, GridDims.Y, GridDims.X, 8 });
            Reset(); // prepare the first episode
        }

        ~Snake() // release native C++ memory used by the environment's state
        {
            _stateFormat.Dispose();
        }

        // Base Environment API overrides

        public override Tensor GetNormalizedState()
        {
            return GetState();
        }

        public override Tensor GetState()
        {
            Tensor state = new(StateFormat.Dimensions[1..].ToArray());

            // Encode the state based on the internal game representation
            int[] contentIndices = new int[3];
            var contSpan = contentIndices.AsSpan();

            int[] directionIndices = new int[3];
            var dirSpan = directionIndices.AsSpan();

            // One-hot encode each part of the snake
            SnakeNode? node = SnakeHead;
            while (node is not null)
            {
                if (ValidPosition(node.Position))
                {
                    OneHotEncodeNode(node, contSpan, dirSpan);
                    state[contentIndices] = 1.0f;
                    state[directionIndices] = 1.0f;
                }

                node = node.Child;
            }

            state[ApplePosition.Y, ApplePosition.X, (int)BoardEncodingOneHot.Apple] = 1.0f;

            return state;
        }

        public override void Reset()
        {
            StepsWithoutApple = 0;
            MaxStepsWithoutApple = InitMaxStepsWithoutApple;
            SnakeLength = 1;

            // Generate new starting snake position and direction
            int startX = Random.Next(0, GridDims.X);
            int startY = Random.Next(0, GridDims.Y);
            int startDir = Random.Next(0, 4);

            SnakeHead = new(x: startX, y: startY) { Direction = startDir };

            GenerateApple(); // generate first apple
        }

        public override int PickAgentAction(Tensor qValues, Tensor? state = null) => Tensor.ArgMax(qValues); // no invalid actions - return highest Q-Value

        public override int PickRandomAction() => Random.Next(ActionCount); // no invalid actions - return random action index

        public override bool ValidAction(int action, Tensor? state = null) => true; // no invalid actions

        public override (float reward, Tensor nextState, bool done) Step(int action, int steps)
        {
            if (steps >= MaxSteps) return (0.0f, GetNormalizedState(), true); // end episode if step limit exceeded

            // Calculate distance from agent to apple before moving
            float xDiff = ApplePosition.X - SnakeHead.Position.X;
            float yDiff = ApplePosition.Y - SnakeHead.Position.Y;
            float prevDist = MathF.Sqrt(xDiff * xDiff + yDiff * yDiff);

            var prevState = GetNormalizedState();

            // Move the snake in the given direction
            int dir = MapAction(action);
            SnakeHead.Move(dir);

            // Calculate reward of the action

            float reward = StepPenalty; // apply per-step penalty

            // Add reward for eating the apple
            if (AteApple())
            {
                reward += AppleReward + LengthRewardMult * SnakeLength;
                StepsWithoutApple = 0;
                prevState.Dispose();
                return (reward, GetNormalizedState(), false);
            }
            else if (Collided()) // add penalty for colliding with the border or snake body and end the episode
            {
                reward += CollisionPenalty;
                return (reward, prevState, true);
            }
            prevState.Dispose();

            StepsWithoutApple++;

            // End episode if agent has taken too many steps to eat the apple
            if (StepsWithoutApple >= MaxStepsWithoutApple) return (TimeoutPenalty, GetNormalizedState(), true);

            // Calculate distance from agent to the apple after moving
            xDiff = ApplePosition.X - SnakeHead.Position.X;
            yDiff = ApplePosition.Y - SnakeHead.Position.Y;
            float newDist = MathF.Sqrt(xDiff * xDiff + yDiff * yDiff);

            reward += DistRewardMult * (prevDist - newDist); // add shaped reward based on change in distance

            // Find number of reachable positions
            float reachable = ReachablePositions(SnakeHead.Position, BlockedCells()) / (float)(GridDims.X * GridDims.Y - SnakeLength);
            reward += ReachableRewardMult * reachable; // add shaped reward based on number of reachable positions

            return (reward, GetNormalizedState(), false);
        }

        public override float TestTrainingProgress(Model agent, int testEpisodes)
        {
            int totalLength = 0;
            DrawPlaying = false;
            for (int i = 0; i < testEpisodes; i++)
            {
                Play(agent);
                totalLength += SnakeLength;
            }
            DrawPlaying = true;

            float averageLength = (float)totalLength / testEpisodes;
            NNNLog.WriteLine($"Agent reached an average length of {averageLength}");
            return averageLength;
        }

        public override void Render(Episode episode, int step)
        {
            // Extract the state at the given step from the episode
            step = Math.Clamp(step, 0, episode.Experiences.Count);
            int action = step > 0 ? episode.Experiences[step - 1].Action : -1;
            float reward = step > 0 ? episode.Experiences[step - 1].Reward : 0.0f;
            string dirMoved = action switch
            {
                (int)Actions.Forward => "Forward",
                (int)Actions.Left => "Left",
                (int)Actions.Right => "Right",
                _ => "Invalid Action Made"
            };

            // Only display basic information about the action taken due to state representation being insufficient to reconstruct the exact board state
            NNNLog.WriteLine($"\nDirection Moved: {dirMoved}, Step: {step}, Reward: {reward}");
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

        // Additional environment-specific functionality

        /// <summary>
        /// Maps the agent's forward/left/right action index to a cardinal direction on the game's grid.
        /// </summary>
        /// <param name="action">Action index to map.</param>
        /// <returns>Index of the corresponding cardinal direction on the game's grid.</returns>
        /// <exception cref="ArgumentException">Action index outside valid range.</exception>
        int MapAction(int action)
        {
            return action switch
            {
                (int)Actions.Forward => SnakeHead.Direction,
                (int)Actions.Left => (SnakeHead.Direction + 3) % 4,
                (int)Actions.Right => (SnakeHead.Direction + 1) % 4,
                _ => throw new ArgumentException("Invalid Action")
            };
        }

        /// <summary>
        /// Finds the one-hot encoding of a snake node.
        /// </summary>
        /// <param name="node">Snake node to encode.</param>
        /// <param name="contentIndices">Span to write one-hot encoding indices for the state content encoding to.</param>
        /// <param name="directionIndices">Span to write one-hot encoding indices for the state direction encoding to.</param>
        static void OneHotEncodeNode(SnakeNode node, Span<int> contentIndices, Span<int> directionIndices)
        {
            contentIndices[0] = node.Position.Y;
            contentIndices[1] = node.Position.X;
            contentIndices.CopyTo(directionIndices);

            if (node.Parent is not null && node.Child is not null)
            {
                contentIndices[2] = (int)BoardEncodingOneHot.Body;
            }
            else if (node.Parent is not null)
            {
                contentIndices[2] = (int)BoardEncodingOneHot.Tail;
            }
            else
            {
                contentIndices[2] = (int)BoardEncodingOneHot.Head;
            }

            directionIndices[2] = node.Direction switch
            {
                (int)Movements.Left => (int)BoardEncodingOneHot.Left,
                (int)Movements.Up => (int)BoardEncodingOneHot.Up,
                (int)Movements.Right => (int)BoardEncodingOneHot.Right,
                (int)Movements.Down => (int)BoardEncodingOneHot.Down,
                _ => throw new Exception("Cannot encode - invalid direction")
            };
        }

        /// <summary>
        /// Generates a new apple on the game's board.
        /// </summary>
        void GenerateApple()
        {
            // Release all native C++ memory used by intermediate tensor instances via 'using'
            using var state = GetBoardState(); // get the current game board

            // Find all positions not occupied by the snake
            List<int> validPositions = new();
            for (int i = 0; i < state.ElementCount; i++)
            {
                if (state[i] == BoardEncoding.Empty) validPositions.Add(i);
            }

            // Select a random empty position index
            int linearPos = validPositions[Random.Next(validPositions.Count)]; // generate random index in linear position list
            var arrayPos = state.GetFullIndices(linearPos); // convert linear index to grid coordinates -> (row, column)

            ApplePosition = new(arrayPos[1], arrayPos[0]); // column -> x, row -> y
        }

        /// <summary>
        /// Checks whether the snake has eaten the current apple.
        /// </summary>
        /// <returns>Whether the snake ate the current apple.</returns>
        bool AteApple()
        {
            if (SnakeHead.Position == ApplePosition)
            {
                SnakeHead.Grow();
                SnakeLength++;
                MaxStepsWithoutApple++;
                GenerateApple();
                return true;
            }
            else
            {
                return false;
            }
        }

        /// <summary>
        /// Checks whether the snake has collided with an obstacle.
        /// </summary>
        /// <returns>Whether the snake has collided with an obstacle.</returns>
        bool Collided()
        {
            return HitWall() || HitBody();
        }

        /// <summary>
        /// Checks whether the snake has collided with the game grid's border.
        /// </summary>
        /// <returns>Whether the snake has collided with a border.</returns>
        bool HitWall()
        {
            return SnakeHead.Position.X < 0 || SnakeHead.Position.X >= GridDims.X || SnakeHead.Position.Y < 0 || SnakeHead.Position.Y >= GridDims.Y;
        }

        /// <summary>
        /// Checks whether the snake has collided with its own body.
        /// </summary>
        /// <returns>Whether the snake has collided with itself.</returns>
        bool HitBody()
        {
            // Compare the head's position with all body positions
            SnakeNode? node = SnakeHead.Child;
            while (node is not null)
            {
                if (SnakeHead.Position == node.Position) return true;
                node = node.Child;
            }
            return false;
        }

        /// <summary>
        /// Counts the number of positions reachable from the given position.
        /// </summary>
        /// <param name="from">Position from which to search.</param>
        /// <param name="blocked">HashSet of all blocked positions.</param>
        /// <returns>Number of unique reachable positions.</returns>
        int ReachablePositions(Int2 from, HashSet<Int2> blocked)
        {
            HashSet<Int2> visited = new(); // HashSet of unique visited positions
            Queue<Int2> queue = new(); // Queue of positions to visit
            queue.Enqueue(from); // add starting position to the queue

            // Iterate through all positions in the Queue
            while (queue.Count > 0)
            {
                var pos = queue.Dequeue(); // get the next position from the queue
                if (!visited.Add(pos)) continue; // skip if already visited position

                // Add each adjacent unblocked position to the queue
                foreach (var neighbor in GetNeighbors(pos))
                {
                    if (!blocked.Contains(neighbor)) queue.Enqueue(neighbor);
                }
            }

            return visited.Count - 1; // discard initial position
        }

        /// <summary>
        /// Get all of the positions adjacent to a given position.
        /// </summary>
        /// <param name="pos">Center position of which to get neighbors.</param>
        /// <returns>List of all adjacent positions.</returns>
        List<Int2> GetNeighbors(Int2 pos)
        {
            // Generate all coordinates adjacent linearly
            List<Int2> neighbors = new() { new(pos.X - 1, pos.Y), new(pos.X, pos.Y - 1), new(pos.X + 1, pos.Y), new(pos.X, pos.Y + 1) };
            List<Int2> validNeighbors = new();

            // Remove all neighbors with invalid positions
            foreach (var neighbor in neighbors)
            {
                if (ValidPosition(neighbor)) validNeighbors.Add(neighbor);
            }

            return validNeighbors;
        }

        /// <summary>
        /// Checks whether a position falls within the game's grid.
        /// </summary>
        /// <param name="pos">Position to check.</param>
        /// <returns>Whether the position is within the game's grid.</returns>
        bool ValidPosition(Int2 pos) => pos.X >= 0 && pos.X < GridDims.X && pos.Y >= 0 && pos.Y < GridDims.Y;

        /// <summary>
        /// Finds all grid cells currently being blocked by the snake.
        /// </summary>
        /// <returns>HashSet of all blocked grid positions.</returns>
        HashSet<Int2> BlockedCells()
        {
            HashSet<Int2> blocked = new();

            // Iterate through all of the snake's nodes
            SnakeNode? node = SnakeHead.Child;
            while (node is not null)
            {
                if (node.Child is not null) blocked.Add(node.Position); // ignore the tail - cannot be collided with
                else break;

                node = node.Child;
            }

            return blocked;
        }

        /// <summary>
        /// Generates a 2D tensor representing the state of every cell within the game's grid.
        /// </summary>
        /// <returns>Tensor encoding each grid position's state.</returns>
        Tensor GetBoardState()
        {
            Tensor state = new(new int[] { GridDims.Y, GridDims.X });

            // Encode all positions occupied by the snake
            SnakeNode node = SnakeHead;
            state[node.Position.Y, node.Position.X] = BoardEncoding.Head;
            while (node.Child is not null)
            {
                node = node.Child;
                state[node.Position.Y, node.Position.X] = (node.Child is not null) ? BoardEncoding.Body : BoardEncoding.Tail;
            }

            // Encode the position occupied by the apple
            state[ApplePosition.Y, ApplePosition.X] = BoardEncoding.Apple;

            return state;
        }

        /// <summary>
        /// Has the given agent play a complete episode of the game.
        /// </summary>
        /// <param name="agent">Agent to be used to play the game.</param>
        public void Play(Model agent)
        {
            bool playing = true;
            while (playing)
            {
                Reset();

                // Play until the agent collides or fails to reach an apple in time
                int stepsWithoutApple = 0;
                while (!Collided())
                {
                    int action;

                    // Release all native C++ memory used by intermediate tensor instances via 'using'
                    using (var normState = GetNormalizedState())
                    using (var wrapped = Tensor.WrapBatch(normState))
                    using (var predicted = agent.Predict(wrapped))
                    {
                        action = PickAgentAction(predicted);
                    }
                    SnakeHead.Move(MapAction(action));

                    if (Collided()) break;

                    if (AteApple()) stepsWithoutApple = 0;
                    else stepsWithoutApple++;

                    if (DrawPlaying)
                    {
                        Console.Clear();
                        DrawSnake();
                    }

                    if (stepsWithoutApple >= MaxStepsWithoutApple) break;

                    if (DrawPlaying) Thread.Sleep(FrameTime);
                }

                if (!DrawPlaying) break;

                NNNLog.WriteLine("\nAgent collided or timed out!");

                playing = GetInput("Watch agent play again? y/n", new() { userInputs[UserInput.Yes], userInputs[UserInput.No] }) == userInputs[UserInput.Yes];
            }
        }

        /// <summary>
        /// Draws the current game board to the console.
        /// </summary>
        void DrawSnake()
        {
            // Release all native C++ memory used by intermediate tensor instances via 'using'
            using var state = GetBoardState(); // get the current state of the board
            NNNLog.WriteLine("Key: A - Apple, H - Snake Head, B - Snake Body, T - Snake Tail\n");
            NNNLog.WriteLine($"Snake Length: {SnakeLength}");

            for (int row = -1; row <= GridDims.Y; row++)
            {
                for (int col = -1; col <= GridDims.X; col++)
                {
                    bool rowEdge = row == -1 || row == GridDims.Y;
                    bool colEdge = col == -1 || col == GridDims.X;
                    if (rowEdge && colEdge) NNNLog.Write("+"); // draw corner
                    else if (rowEdge) NNNLog.Write("-"); // draw top/bottom edge
                    else if (colEdge) NNNLog.Write("|"); // draw left/right edge
                    else
                    {
                        // Fill the cell based on its encoding
                        string fill = state[row, col] switch
                        {
                            BoardEncoding.Head => "H",
                            BoardEncoding.Body => "B",
                            BoardEncoding.Tail => "T",
                            BoardEncoding.Apple => "A",
                            _ => " "
                        };
                        NNNLog.Write(fill);
                    }
                }

                NNNLog.Write("\n");
            }
        }

        /// <summary>
        /// Shows the instructions for the environment's demonstration.
        /// </summary>
        static void ShowDemoInstructions()
        {
            NNNLog.WriteLine("Welcome to the Snake agent demonstration.");
            NNNLog.WriteLine("The model has one convolutional layer with 32 filters and 3x3 kernels, followed by 2 convolutional layers, each with 64 filters and 3x3 kernels.");
            NNNLog.WriteLine("These are followed by a dense layer with 256 neurons which flattens the output of the third convolutional layer.");
            NNNLog.WriteLine("Finally, the model has an output layer with 3 neurons, one for each of the possible actions - left, forward, and right.");
            NNNLog.WriteLine("The agent receives a one-hot encoded view of the game board with 8 encoding layers - apple, snake head, snake body, snake tail,");
            NNNLog.WriteLine("and one for each of the possible directions a snake segment could move in on the next step.");
            NNNLog.WriteLine("This agent was trained over the course of roughly 10,000 games of Snake.");
            NNNLog.WriteLine("This demo also uses a smaller 10x10 game board for training efficiency purposes.");
            NNNLog.WriteLine("The model is nowhere near perfect, and is unlikely to reach particularly high scores.");
            NNNLog.WriteLine("Keep in mind that there may be certain initial starting layouts in which it may just simply fail.");
            NNNLog.WriteLine("Feel free to run the demo again if that were to happen.\n");
            NNNLog.WriteLine("Press any key to continue...");
            Console.ReadKey();
        }

        /// <summary>
        /// Class representing a single node of the linked list representing the snake.
        /// </summary>
        class SnakeNode
        {
            // Linked list properties
            /// <summary>
            /// Node immediately ahead of this snake node.
            /// </summary>
            public SnakeNode? Parent { get; }
            /// <summary>
            /// Node immediately behind this snake node.
            /// </summary>
            public SnakeNode? Child { get; private set; } = null;

            // Position properties
            /// <summary>
            /// Direction the snake node is currently facing.
            /// </summary>
            public int Direction { get; set; }
            /// <summary>
            /// Current position of the snake node.
            /// </summary>
            public Int2 Position { get; set; }
            /// <summary>
            /// Previous position of the snake node.
            /// </summary>
            Int2 PrevPosition { get; set; } = new();

            /// <summary>
            /// Initializes a new node representing a segment of the snake.
            /// </summary>
            /// <param name="parent">Node ahead of the new node in the linked list.</param>
            /// <param name="x">X coordinate of the new node.</param>
            /// <param name="y">Y coordinate of the new node.</param>
            public SnakeNode(SnakeNode? parent = null, int x = 0, int y = 0)
            {
                Parent = parent;
                Position = new(x, y);
            }

            /// <summary>
            /// Moves the snake node in the given direction.
            /// </summary>
            /// <param name="dir">Cardinal direction in which to move.</param>
            /// <exception cref="ArgumentException">Direction index outside valid range.</exception>
            public void Move(int dir)
            {
                PrevPosition = Position;

                Position = dir switch
                {
                    (int)Movements.Left => new(Position.X - 1, Position.Y),
                    (int)Movements.Up => new(Position.X, Position.Y - 1),
                    (int)Movements.Right => new(Position.X + 1, Position.Y),
                    (int)Movements.Down => new(Position.X, Position.Y + 1),
                    _ => throw new ArgumentException("Invalid Movement")
                };

                Child?.Move(Direction); // recursively move all snake nodes in the linked list

                Direction = dir;
            }

            /// <summary>
            /// Extends the snake by one node.
            /// </summary>
            public void Grow()
            {
                if (Child is not null)
                {
                    Child.Grow(); // recurse to the tail node through the linked list
                }
                else
                {
                    Child = new(this, PrevPosition.X, PrevPosition.Y); // add a new node at the current snake node's previous position
                }
            }
        }

        /// <summary>
        /// Struct representing a position within the game's grid.
        /// </summary>
        struct Int2
        {
            /// <summary>
            /// X coordinate of the position within the grid.
            /// </summary>
            public int X { get; set; }
            /// <summary>
            /// Y coordinate of the position within the grid.
            /// </summary>
            public int Y { get; set; }

            /// <summary>
            /// Creates a new position instance.
            /// </summary>
            /// <param name="x">X coordinate of the new position within the grid.</param>
            /// <param name="y">Y coordinate of the new position within the grid.</param>
            public Int2(int x = 0, int y = 0)
            {
                X = x;
                Y = y;
            }

            // Equality overrides

            /// <summary>
            /// Compares the X and Y coordinates of two positions.
            /// </summary>
            /// <param name="a">First position to compare.</param>
            /// <param name="b">Second position to compare.</param>
            /// <returns>Whether the X and Y coordinates of the two positions are equal.</returns>
            public static bool operator ==(Int2 a, Int2 b)
            {
                return a.X == b.X && a.Y == b.Y;
            }

            /// <summary>
            /// Compares the X and Y coordinates of two positions.
            /// </summary>
            /// <param name="a">First position to compare.</param>
            /// <param name="b">Second position to compare.</param>
            /// <returns>Whether the X and Y coordinates of the two positions are not equal.</returns>
            public static bool operator !=(Int2 a, Int2 b)
            {
                return !(a == b);
            }

            /// <summary>
            /// Compares an object to this position.
            /// </summary>
            /// <param name="obj">Object to compare.</param>
            /// <returns>Whether the object is also a position and it and this position have equal X and Y coordinates.</returns>
            public override readonly bool Equals(object? obj) => obj is Int2 other && Equals(other);

            /// <summary>
            /// Compares another position to this position.
            /// </summary>
            /// <param name="other">Position to compare.</param>
            /// <returns>Whether the positions have equal X and Y coordinates.</returns>
            public readonly bool Equals(Int2 other) => this == other;

            /// <summary>
            /// Generates a HashCode for this position based on its X and Y coordinates.
            /// </summary>
            /// <returns>HashCode for this node.</returns>
            public override readonly int GetHashCode() => HashCode.Combine(X, Y);
        }
    }
}
