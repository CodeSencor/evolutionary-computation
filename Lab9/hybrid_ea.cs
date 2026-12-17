#!/usr/bin/env dotnet
#:project ../EvoToolbox/EvoToolbox.csproj

using System.Diagnostics;
using EvoToolbox.Algorithms;
using EvoToolbox.Constructs;
using EvoToolbox.Objects;
using EvoToolbox.Utilities;
using Path = EvoToolbox.Objects.Path;

// MSLS time = average running time of one MSLS run in Lab6 (tspaS_MSLS.csv / tspbS_MSLS.csv)
(string Instance, string Prefix, double MslsTimeMs)[] instances =
{
    ("TSPA", "tspa", 2994.66),
    ("TSPB", "tspb", 2980.06),
};

double? timeLimitMs = null;
for (int i = 0; i < args.Length; i++)
{
    if (args[i].ToLowerInvariant() == "--time" && i + 1 < args.Length
        && double.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out var ms))
    {
        timeLimitMs = ms;
        i++;
        continue;
    }
    Console.WriteLine($"Unknown or incomplete argument: {args[i]}");
    Console.WriteLine("Usage: [--time <ms>]   (default: the average MSLS time of the instance from Lab6)");
    return;
}

foreach (var (instance, prefix, mslsTimeMs) in instances)
{
    var path = $"{instance}.csv";
    if (!File.Exists(path))
    {
        Console.WriteLine($"Skipping {instance}: {path} not found.");
        continue;
    }

    Console.WriteLine($"Running {instance}...");
    new Solver(path).Run(prefix, timeLimitMs ?? mslsTimeMs);
}

class Solver
{
    private const int Runs = 20;
    private const int PopulationSize = 20;
    private const double StagnationFraction = 0.25;
    private const int Operator1 = 0, Operator2 = 1;

    private readonly Node[] masterArray;
    private readonly byte upTo;
    private readonly Random random = new(42);
    private readonly MoveListSearch localSearch;
    private readonly CycleRepair repair;

    public Solver(string instancePath)
    {
        masterArray = DataUtility.ImportNodes(instancePath);
        upTo = (byte)(masterArray.Length / 2 + (masterArray.Length % 2 == 0 ? 0 : 1));
        localSearch = new MoveListSearch(masterArray);
        repair = new CycleRepair(masterArray);
    }

    public void Run(string filePrefix, double timeLimitMs)
    {
        Console.WriteLine($"  time limit {timeLimitMs:F2} ms");
        var timeLimit = (long)(timeLimitMs * 1000);
        var iterationRows = new List<string> { "Method,Iterations,Replacements,Injections" };
        foreach (var (name, recombination, useLocalSearch) in new[]
                 { ("EA_OP1", Operator1, true), ("EA_OP2", Operator2, true), ("EA_OP2_noLS", Operator2, false) })
        {
            List<Path> paths = new(Runs);
            List<long> times = new(Runs);
            List<long> objectives = new(Runs);
            List<int> iterations = new(Runs);
            List<int> replacements = new(Runs);
            List<int> injections = new(Runs);
            for (int run = 0; run < Runs; run++)
            {
                var watch = Stopwatch.StartNew();
                var (best, bestObjective, its, repl, inj) =
                    EvolutionaryAlgorithm(timeLimit, recombination, useLocalSearch);
                watch.Stop();

                paths.Add(best);
                times.Add(watch.Elapsed.Ticks / TimeSpan.TicksPerMicrosecond);
                objectives.Add(bestObjective);
                iterations.Add(its);
                replacements.Add(repl);
                injections.Add(inj);
                iterationRows.Add($"{name},{its},{repl},{inj}");
            }

            DataUtility.ExportPaths($"{filePrefix}S_{name}.csv", (paths, times));
            Console.WriteLine($"  {name,-12}  objective {objectives.Average():F2} ({objectives.Min()} - {objectives.Max()}), " +
                              $"time {times.Average() / 1000:F3} ms, " +
                              $"iterations {iterations.Average():F1} ({iterations.Min()} - {iterations.Max()}), " +
                              $"replacements {replacements.Average():F1}, injections {injections.Average():F1}");
        }
        File.WriteAllLines($"{filePrefix}_EA_iterations.csv", iterationRows);
    }

    // 1. Hybrid EA: 20 distinct local optima, then steady state: two distinct parents -> recombination
    //    (-> local search) -> insert when better than the worst member, until the time limit
    private (Path Best, long Objective, int Iterations, int Replacements, int Injections) EvolutionaryAlgorithm(
        long timeLimitMicroseconds, int recombination, bool useLocalSearch)
    {
        var watch = Stopwatch.StartNew();

        // elite population of distinct local optima
        var population = new List<(byte[] Solution, long Objective, string Key)>();
        int attempts = 0;
        while (population.Count < PopulationSize)
        {
            if (++attempts > 100 * PopulationSize)
            {
                throw new Exception($"could not build a population of {PopulationSize} distinct local optima");
            }
            localSearch.Load(RandomStart());
            localSearch.Search();
            var cycle = Snapshot();
            var key = Canonical(cycle);
            if (population.All(member => member.Key != key))
            {
                population.Add((cycle, localSearch.Objective, key));
            }
        }

        long bestObjective = long.MaxValue;
        byte[] bestCycle = null!;
        foreach (var member in population)
        {
            if (member.Objective < bestObjective)
            {
                bestObjective = member.Objective;
                bestCycle = member.Solution;
            }
        }

        long stagnationLimit = (long)(timeLimitMicroseconds * StagnationFraction);
        long lastReplacement = 0; // elapsed microseconds of the last population replacement
        int iterations = 0, replacements = 0, injections = 0;

        while (watch.Elapsed.Ticks / TimeSpan.TicksPerMicrosecond < timeLimitMicroseconds)
        {
            // two distinct parents, uniform probability
            int first = random.Next(PopulationSize);
            int second = random.Next(PopulationSize - 1);
            if (second >= first)
            {
                second++;
            }

            byte[] offspring = recombination == Operator1
                ? RecombineOperator1(population[first].Solution, population[second].Solution)
                : RecombineOperator2(population[first].Solution, population[second].Solution);
            iterations++;

            localSearch.Load(offspring);
            if (useLocalSearch)
            {
                localSearch.Search();
            }
            long objective = localSearch.Objective;

            // self-check: the objective tracked through the move deltas must match the recomputed one
            if (objective != localSearch.RecomputeObjective())
            {
                throw new Exception($"tracked objective {objective} != real objective {localSearch.RecomputeObjective()}");
            }

            var cycle = Snapshot();
            var key = Canonical(cycle);
            int worst = 0;
            for (int member = 1; member < population.Count; member++)
            {
                if (population[member].Objective > population[worst].Objective)
                {
                    worst = member;
                }
            }
            long elapsed = watch.Elapsed.Ticks / TimeSpan.TicksPerMicrosecond;

            if (population.All(member => member.Key != key) && objective < population[worst].Objective)
            {
                population[worst] = (cycle, objective, key);
                replacements++;
                lastReplacement = elapsed;
                if (objective < bestObjective)
                {
                    bestObjective = objective;
                    bestCycle = cycle;
                }
            }
            else if (elapsed - lastReplacement > stagnationLimit)
            {
                // no replacement for too long (premature convergence): inject a fresh random start + local search
                localSearch.Load(RandomStart());
                localSearch.Search();
                var fresh = Snapshot();
                var freshKey = Canonical(fresh);
                if (population.All(member => member.Key != freshKey))
                {
                    population[worst] = (fresh, localSearch.Objective, freshKey);
                    injections++;
                    if (localSearch.Objective < bestObjective)
                    {
                        bestObjective = localSearch.Objective;
                        bestCycle = fresh;
                    }
                }
                lastReplacement = elapsed;
            }
        }

        localSearch.Load(bestCycle);
        return (localSearch.Solution, localSearch.Objective, iterations, replacements, injections);
    }

    // 2. OP1: common nodes and edges form common subpaths, filled with random nodes up to ceil(n/2) selected
    //    nodes, connected in random order, each subpath traversed in a random direction
    private byte[] RecombineOperator1(byte[] parentA, byte[] parentB)
    {
        var inA = new bool[masterArray.Length];
        foreach (var v in parentA)
        {
            inA[v] = true;
        }
        var inB = new bool[masterArray.Length];
        foreach (var v in parentB)
        {
            inB[v] = true;
        }

        // neighbours of each node in parent B (a cycle: two per node)
        var bNeighbours = new int[2 * masterArray.Length];
        for (int i = 0; i < parentB.Length; i++)
        {
            bNeighbours[2 * parentB[i]] = parentB[(i + 1) % parentB.Length];
            bNeighbours[2 * parentB[i] + 1] = parentB[(i - 1 + parentB.Length) % parentB.Length];
        }

        // common edges: pairs consecutive in both parents (every node keeps degree <= 2 in the common graph)
        var adjacency = new List<byte>[masterArray.Length];
        for (int i = 0; i < parentA.Length; i++)
        {
            int u = parentA[i], v = parentA[(i + 1) % parentA.Length];
            if (bNeighbours[2 * u] != v && bNeighbours[2 * u + 1] != v)
            {
                continue; // the edge is not consecutive in parent B either
            }
            (adjacency[u] ??= new List<byte>()).Add((byte)v);
            (adjacency[v] ??= new List<byte>()).Add((byte)u);
        }

        // connected components of the common edges, ordered into subpaths
        var subpaths = new List<List<byte>>();
        var visited = new bool[masterArray.Length];
        for (int v = 0; v < masterArray.Length; v++)
        {
            if (!inA[v] || !inB[v] || visited[v])
            {
                continue;
            }
            var component = new List<byte>();
            var stack = new Stack<byte>();
            stack.Push((byte)v);
            while (stack.Count > 0)
            {
                int u = stack.Pop();
                if (visited[u])
                {
                    continue;
                }
                visited[u] = true;
                component.Add((byte)u);
                foreach (var w in adjacency[u] ?? [])
                {
                    if (!visited[w])
                    {
                        stack.Push(w);
                    }
                }
            }

            var subpath = new List<byte>();
            if (component.All(u => (adjacency[u] ?? []).Count == 2))
            {
                // cyclic component: break at a random node and walk from there
                subpath.Add(component[random.Next(component.Count)]);
                while (subpath.Count < component.Count)
                {
                    var options = (adjacency[subpath[^1]] ?? []).Where(w => !subpath.Contains(w)).ToArray();
                    subpath.Add(options[random.Next(options.Length)]);
                }
            }
            else
            {
                // path component (or a single isolated common node): start at an endpoint and walk to the other
                int end = component.FirstOrDefault(u => (adjacency[u] ?? []).Count == 1, component[0]);
                subpath.Add((byte)end);
                while (subpath.Count < component.Count)
                {
                    byte last = subpath[^1], previous = subpath.Count >= 2 ? subpath[^2] : last;
                    subpath.Add((adjacency[last] ?? []).First(w => w != previous));
                }
            }
            subpaths.Add(subpath);
        }

        // fill the cycle with random nodes not present in the offspring (single-node subpaths),
        // up to the required number of selected nodes (ceil(n/2) = 50% of all nodes)
        int commonCount = 0;
        for (int v = 0; v < masterArray.Length; v++)
        {
            if (inA[v] && inB[v])
            {
                commonCount++;
            }
        }
        var pool = Enumerable.Range(0, masterArray.Length).Where(v => !(inA[v] && inB[v])).ToArray();
        random.Shuffle(pool);
        for (int i = 0; i < upTo - commonCount; i++)
        {
            subpaths.Add([(byte)pool[i]]);
        }

        // connect the subpaths in random order, each one traversed in a random direction
        var order = Enumerable.Range(0, subpaths.Count).ToArray();
        random.Shuffle(order);
        var child = new byte[upTo];
        int at = 0;
        foreach (var index in order)
        {
            var subpath = subpaths[index];
            if (random.Next(2) == 0)
            {
                subpath.Reverse();
            }
            foreach (var v in subpath)
            {
                child[at++] = v;
            }
        }
        return child;
    }

    // 3. OP2: one parent is the base (drawn at random), the nodes not present in the other parent are removed
    //    (order and traversal direction of the base preserved), the cycle is repaired with the heuristic of Lab7
    private byte[] RecombineOperator2(byte[] parentA, byte[] parentB)
    {
        (byte[] Base, byte[] Other) = random.Next(2) == 0 ? (parentA, parentB) : (parentB, parentA);
        var inOther = new bool[masterArray.Length];
        foreach (var v in Other)
        {
            inOther[v] = true;
        }
        var partial = Base.Where(v => inOther[v]).ToList();
        if (partial.Count == 0)
        {
            // disjoint parents (practically impossible with 100 of 200 nodes): seed the repair with one random node
            partial.Add(masterArray[random.Next(masterArray.Length)].Index);
        }
        return repair.Repair(partial);
    }

    private byte[] Snapshot() => Enumerable.Range(0, upTo).Select(i => localSearch.Solution[(byte)i].Index).ToArray();

    // 4. Random starting solution
    private byte[] RandomStart()
    {
        var nodes = masterArray.Select(n => n.Index).ToArray();
        random.Shuffle(nodes);
        return nodes[..upTo];
    }

    // Canonical key of a cycle: the lexicographically smallest string over all its rotations and reflections, so
    // two cycles match when they are the same solution up to rotation and reflection (a cycle has no start and
    // no direction; an objective value alone would collide between different solutions)
    private string Canonical(byte[] cycle)
    {
        string best = ToKey(cycle, false);
        var rotated = new byte[cycle.Length];
        for (int start = 1; start < cycle.Length; start++)
        {
            for (int i = 0; i < cycle.Length; i++)
            {
                rotated[i] = cycle[(start + i) % cycle.Length];
            }
            string forward = ToKey(rotated, false), backward = ToKey(rotated, true);
            if (string.CompareOrdinal(forward, best) < 0)
            {
                best = forward;
            }
            if (string.CompareOrdinal(backward, best) < 0)
            {
                best = backward;
            }
        }
        return best;
    }

    private static string ToKey(byte[] cycle, bool reverse)
    {
        var key = new char[cycle.Length];
        for (int i = 0; i < cycle.Length; i++)
        {
            key[i] = (char)(reverse ? cycle[cycle.Length - 1 - i] : cycle[i]);
        }
        return new string(key);
    }
}