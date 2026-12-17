using EvoToolbox.Constructs;
using EvoToolbox.Objects;

namespace EvoToolbox.Algorithms;

// Repair: greedy cycle + weighted 2-regret (score = regret - best insertion cost, weights 1:1, the best greedy
// heuristic of Lab2) inserting into the partial cycle until it has ceil(n/2) nodes again. Every not selected node
// (also the removed ones) can be inserted. Faithful copy of the repair of Lab7/LNS.cs, shared with Lab9.
public class CycleRepair
{
    private const double RegretWeight = 1.0, DeltaWeight = 1.0;

    private readonly Node[] masterArray;
    private readonly DistanceMatrix distanceMatrix;
    private readonly byte upTo;

    public CycleRepair(Node[] masterArray)
    {
        this.masterArray = masterArray;
        distanceMatrix = new DistanceMatrix(masterArray);
        upTo = (byte)(masterArray.Length / 2 + (masterArray.Length % 2 == 0 ? 0 : 1));
    }

    public byte[] Repair(List<byte> partial)
    {
        var used = new bool[masterArray.Length];
        foreach (var v in partial)
        {
            used[v] = true;
        }

        while (partial.Count < upTo)
        {
            int count = partial.Count,
                chosenK = -1,
                chosenPos = -1,
                chosenDelta = int.MaxValue;
            double bestScore = double.NegativeInfinity;

            for (int k = 0; k < masterArray.Length; k++)
            {
                if (used[k])
                {
                    continue;
                }

                int best1 = int.MaxValue,
                    best2 = int.MaxValue,
                    pos1 = -1;
                for (int j = 0; j < count; j++)
                {
                    int a = partial[j], b = partial[(j + 1) % count];
                    int delta = Distance(a, k) + Distance(k, b) - Distance(a, b) + masterArray[k].Cost;
                    if (delta < best1)
                    {
                        best2 = best1;
                        best1 = delta;
                        pos1 = j + 1;
                    }
                    else if (delta < best2)
                    {
                        best2 = delta;
                    }
                }

                int regret = best2 == int.MaxValue ? 0 : best2 - best1;
                double score = RegretWeight * regret - DeltaWeight * best1;
                if (score > bestScore || (score == bestScore && best1 < chosenDelta))
                {
                    bestScore = score;
                    chosenK = k;
                    chosenPos = pos1;
                    chosenDelta = best1;
                }
            }

            used[chosenK] = true;
            partial.Insert(chosenPos, (byte)chosenK);
        }
        return partial.ToArray();
    }

    private int Distance(int a, int b) => (int)distanceMatrix.Distance(masterArray[a], masterArray[b]);
}