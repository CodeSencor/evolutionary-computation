#!/usr/bin/env dotnet
#:project ../EvoToolbox/EvoToolbox.csproj
// Lab8 - global convexity tests.
// For each instance: 1000 local optima (random start from Lab1 + greedy local search from Lab3) and for each of them
// the similarity (common edges, common selected nodes) to:
//   - best_1000: the best of the 1000 local optima,
//   - best_ever: the best ILS solution from the Lab6 report,
//   - all other local optima (average).
// Output: <instance>_local_optima.csv and <instance>_best_ever.csv; charts and report: lab8_report.py.
using System.Globalization;
using EvoToolbox.Constructs;
using EvoToolbox.Objects;
using EvoToolbox.Utilities;
using Path = EvoToolbox.Objects.Path;

const int Count = 1000;

// best_ever: Lab6 report, ILS best run (perturbation sizes 8 x 11, then 20)
(string Instance, long Objective, byte[] Nodes)[] bestEver =
{
    ("TSPA", 71500, new byte[]
    {
        140, 144, 67, 16, 51, 156, 35, 185, 102, 28, 180, 132, 76, 4, 71, 157, 91, 80, 48, 31, 60, 116, 149, 63, 168,
        49, 108, 152, 100, 123, 83, 160, 97, 127, 69, 129, 104, 171, 2, 189, 187, 30, 141, 87, 45, 73, 135, 114, 181,
        192, 158, 58, 84, 134, 72, 176, 174, 85, 1, 169, 3, 50, 93, 113, 89, 42, 106, 150, 151, 182, 57, 64, 107, 88,
        78, 193, 153, 170, 146, 159, 130, 47, 147, 101, 29, 178, 184, 136, 186, 164, 8, 54, 9, 33, 131, 36, 177, 52,
        179, 53,
    }),
    ("TSPB", 48165, new byte[]
    {
        66, 67, 24, 34, 152, 181, 167, 73, 59, 85, 51, 82, 87, 179, 88, 99, 171, 17, 74, 20, 2, 14, 153, 90, 129, 127,
        80, 192, 162, 54, 78, 10, 114, 196, 61, 105, 94, 81, 187, 70, 190, 104, 76, 185, 57, 89, 48, 96, 198, 121, 42,
        147, 116, 37, 146, 13, 149, 28, 145, 158, 177, 125, 170, 115, 6, 29, 132, 197, 36, 175, 134, 45, 157, 60, 40,
        71, 155, 97, 154, 140, 47, 38, 21, 30, 183, 69, 160, 172, 136, 133, 120, 8, 117, 72, 46, 86, 184, 3, 151, 27,
    }),
};

foreach (var (instance, objective, nodes) in bestEver)
{
    Console.WriteLine($"Running {instance}...");
    new Solver($"{instance}.csv").Run(instance.ToLower(), Count, nodes, objective);
}

class Solver
{
    private readonly Node[] masterArray;
    private readonly DistanceMatrix distanceMatrix;
    private readonly byte upTo;
    private readonly Random random = new(42);

    // move lists as in Lab3: edge swaps (position, position), exchanges (position, index in the not selected nodes)
    private List<(byte, byte)> possibleEdgeSwaps = new();
    private List<(byte, byte)> possibleExchanges = new();
    private readonly HashSet<int> allNodes;

    public Solver(string instancePath)
    {
        masterArray = DataUtility.ImportNodes(instancePath);
        distanceMatrix = new DistanceMatrix(masterArray);
        upTo = (byte)(masterArray.Length / 2 + masterArray.Length % 2);
        allNodes = Enumerable.Range(0, masterArray.Length).ToHashSet();

        for (int i = 0; i < upTo - 2; i++)
            for (int j = i + 2; j < upTo; j++)
                if (!(i == 0 && j == upTo - 1)) // these two edges share a node
                    possibleEdgeSwaps.Add(((byte)i, (byte)j));

        for (int i = 0; i < upTo; i++)
            for (int j = 0; j < masterArray.Length - upTo; j++)
                possibleExchanges.Add(((byte)i, (byte)j));
    }

    public void Run(string prefix, int count, byte[] bestEver, long bestEverObjective)
    {
        if (Objective(bestEver) != bestEverObjective)
            throw new Exception($"best_ever: objective {Objective(bestEver)}, expected {bestEverObjective}");

        var optima = GenerateRandom(count).Select(LocalSearch).ToArray();
        var objectives = optima.Select(Objective).ToArray();
        int best1000 = Array.IndexOf(objectives, objectives.Min());
        Console.WriteLine($"  local optima: avg {objectives.Average():F2}, min {objectives.Min()}, max {objectives.Max()}");

        // sum of the similarities to all other local optima
        var edgesSum = new double[count];
        var nodesSum = new double[count];
        for (int a = 0; a < count; a++)
        {
            for (int b = a + 1; b < count; b++)
            {
                var (edges, nodes) = MeasureSimilarity(optima[a], optima[b]);
                edgesSum[a] += edges;
                edgesSum[b] += edges;
                nodesSum[a] += nodes;
                nodesSum[b] += nodes;
            }
        }

        var rows = new List<string> { "Objective;EdgesBest1000;NodesBest1000;EdgesBestEver;NodesBestEver;EdgesAvg;NodesAvg;Nodes" };
        for (int a = 0; a < count; a++)
        {
            var toBest1000 = MeasureSimilarity(optima[a], optima[best1000]);
            var toBestEver = MeasureSimilarity(optima[a], bestEver);
            string best1000Columns = a == best1000 ? ";" : $"{toBest1000.Edges};{toBest1000.Nodes}"; // itself: empty
            string average = string.Create(CultureInfo.InvariantCulture,
                $"{edgesSum[a] / (count - 1):F4};{nodesSum[a] / (count - 1):F4}");
            rows.Add($"{objectives[a]};{best1000Columns};{toBestEver.Edges};{toBestEver.Nodes};{average};" +
                     string.Join(' ', optima[a]));
        }
        File.WriteAllLines($"{prefix}_local_optima.csv", rows);
        File.WriteAllLines($"{prefix}_best_ever.csv",
            ["Objective;Nodes", $"{bestEverObjective};{string.Join(' ', bestEver)}"]);
        Console.WriteLine($"  -> {prefix}_local_optima.csv, {prefix}_best_ever.csv");
    }

    // ---- similarity -------------------------------------------------------------------------------------------

    // (number of common edges, number of common selected nodes)
    private static (int Edges, int Nodes) MeasureSimilarity(byte[] first, byte[] second)
    {
        var firstEdges = Edges(first).ToHashSet();
        var firstNodes = first.ToHashSet();
        return (Edges(second).Count(firstEdges.Contains), second.Count(firstNodes.Contains));
    }

    // undirected edges of a cycle, each as (smaller node, larger node)
    private static IEnumerable<(byte, byte)> Edges(byte[] cycle) =>
        cycle.Select((v, i) =>
        {
            byte w = cycle[(i + 1) % cycle.Length];
            return v < w ? (v, w) : (w, v);
        });

    private long Objective(byte[] cycle)
    {
        long sum = 0;
        for (int i = 0; i < cycle.Length; i++)
            sum += distanceMatrix.Distance(masterArray[cycle[i]], masterArray[cycle[(i + 1) % cycle.Length]])
                   + masterArray[cycle[i]].Cost;
        return sum;
    }

    // ---- random solutions (Lab1) ------------------------------------------------------------------------------

    // draw nodes at random until an unused one comes up
    private List<byte[]> GenerateRandom(int count)
    {
        var r = new Random(42);
        var usedNodes = new HashSet<byte>();
        var paths = new List<byte[]>(count);
        for (int i = 0; i < count; i++)
        {
            var path = new List<byte>(upTo);
            for (int j = 0; j < upTo; j++)
            {
                byte idx;
                while (usedNodes.Contains(idx = (byte)r.Next(0, masterArray.Length)))
                    ;
                path.Add(idx);
                usedNodes.Add(idx);
            }
            usedNodes.Clear();
            paths.Add(path.ToArray());
        }
        return paths;
    }

    // ---- greedy local search (Lab3) ---------------------------------------------------------------------------

    // loop of Lab3 Hypersolver (greedy, edge swaps): shuffle the moves, run GreedySolver until no improvement
    private byte[] LocalSearch(byte[] start)
    {
        var solution = (new Path(masterArray), new HashSet<int>());
        foreach (var v in start)
        {
            solution.Item1.AppendNode(v);
            solution.Item2.Add(v);
        }

        bool improvement = true;
        while (improvement)
        {
            var usableNodes = allNodes.Except(solution.Item2).ToArray();
            possibleExchanges = [.. possibleExchanges.Shuffle()];
            possibleEdgeSwaps = [.. possibleEdgeSwaps.Shuffle()];
            GreedySolver(solution, masterArray, distanceMatrix, possibleExchanges, possibleEdgeSwaps, usableNodes,
                random, ref improvement, NeighborhoodType.EDGE_SWAP);
        }
        return Enumerable.Range(0, upTo).Select(i => solution.Item1[(byte)i].Index).ToArray();
    }

    // copied unchanged from Lab3: applies the first improving move (moves browsed in a random order)
    void GreedySolver((Path solution, HashSet<int> usedNodes) p, Node[] masterArray, DistanceMatrix distanceMatrix, List<(byte, byte)> possibleExchanges, List<(byte, byte)> possibleSwaps, int[] usableNodes, Random random, ref bool improvement, NeighborhoodType neighborhoodType)
    {
        improvement = false;
        int exchanges = 0, swaps = 0;
        while (exchanges < possibleExchanges.Count || swaps < possibleSwaps.Count)
        {
            var coinToss = exchanges < possibleExchanges.Count && swaps < possibleSwaps.Count ?
                random.Next(2)
                : exchanges < possibleExchanges.Count ? 1 : 0;
            if (coinToss == 0)
            {
                var swapPair = possibleSwaps[swaps++];
                var trial = neighborhoodType switch
                {
                    NeighborhoodType.NODE_SWAP => p.solution.TestNodeSwap(swapPair.Item1, swapPair.Item2, distanceMatrix),
                    NeighborhoodType.EDGE_SWAP => p.solution.TestEdgeSwap(swapPair.Item1, swapPair.Item2, distanceMatrix),
                    _ => throw new Exception("Invalid SolveMode.")
                };
                if (trial < 0)
                { 
                    switch(neighborhoodType)
                    {
                        case NeighborhoodType.NODE_SWAP:
                            p.solution.NodeSwap(swapPair.Item1, swapPair.Item2);
                            break;
                        case NeighborhoodType.EDGE_SWAP:
                            p.solution.EdgeSwap(swapPair.Item1, swapPair.Item2);
                            break;
                        default:
                            throw new Exception("Invalid SolveMode.");
                    };
                    improvement = true;
                    break;
                }
            }
            else
            {
                var exchangePair = possibleExchanges[exchanges++];
                var newNode = masterArray[usableNodes[exchangePair.Item2]];
                var trial = p.solution.TestNodeExchange(exchangePair.Item1, newNode,
                    distanceMatrix);
                if (trial < 0)
                {
                    p.usedNodes.Remove(p.solution[exchangePair.Item1].Index);
                    p.usedNodes.Add(newNode.Index);
                    p.solution.NodeExchange(p.solution[exchangePair.Item1].Index, newNode.Index);
                    
                    improvement = true;
                    break;
                }
            }
        }
    }
}

public enum NeighborhoodType
{
    NODE_SWAP,
    EDGE_SWAP
}

