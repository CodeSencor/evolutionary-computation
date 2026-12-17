using EvoToolbox.Constructs;
using EvoToolbox.Objects;
using Path = EvoToolbox.Objects.Path;
using Move = (int Delta, int Kind, int A, int B, int C, int D);

namespace EvoToolbox.Algorithms;

// A move is a tuple (Delta, Kind, A, B, C, D) of node indices, so the sorted list orders moves from the best.
//   Kind 0, node exchange:  remove edges (A, B), (B, C), put not selected node D in place of B.
//   Kind 1, edges exchange: remove edges A -> B and C -> D, add edges (A, C) and (B, D).
//                           Applicable when both removed edges have the saved relative direction.
// Steepest local search with the list of improving moves (LM), as in Lab5; every improving move of the current
// solution is evaluated, also the edge exchanges with one edge relatively inverted. Faithful copy of the local
// search of Lab5-Lab7, shared through the toolbox (Labs 1-8 keep their private copies).
public class MoveListSearch
{
    private const int NodeExchange = 0, EdgeExchange = 1;

    private readonly Node[] masterArray;
    private readonly DistanceMatrix distanceMatrix;
    private readonly byte upTo;

    // position[v] = position of node v in the solution, or -1 when v is not selected
    private readonly int[] position;

    private Path solution = null!;
    private long objective;

    // LM - list of improving moves, ordered from the best to the worst
    private readonly SortedSet<Move> moves = new();

    public MoveListSearch(Node[] masterArray)
    {
        this.masterArray = masterArray;
        distanceMatrix = new DistanceMatrix(masterArray);
        upTo = (byte)(masterArray.Length / 2 + (masterArray.Length % 2 == 0 ? 0 : 1));
        position = new int[masterArray.Length];
    }

    public Path Solution => solution;

    public long Objective => objective;

    // Load a solution given as the master indices of its nodes in cycle order
    public void Load(byte[] start)
    {
        solution = new Path(masterArray);
        Array.Fill(position, -1);
        foreach (var v in start)
        {
            position[v] = solution.Count;
            solution.AppendNode(v);
        }
        objective = RecomputeObjective();
    }

    public void Search()
    {
        moves.Clear();
        EvaluateAll(AddImproving);
        bool justEvaluated = true;
        var stale = new List<Move>();
        while (true)
        {
            Move? found = null;
            stale.Clear();
            foreach (var m in moves)
            {
                var state = Check(m);
                if (state == MoveState.Remove)
                {
                    stale.Add(m);
                }
                else if (state == MoveState.Apply)
                {
                    found = m;
                    break;
                }
                // MoveState.Keep: edges exist but in a different relative direction, browse further
            }
            foreach (var m in stale)
            {
                moves.Remove(m);
            }

            if (found is Move move)
            {
                moves.Remove(move);
                Apply(move);
                EvaluateNew(move);
                justEvaluated = false;
                continue;
            }

            if (justEvaluated)
            {
                return;
            }
            // no applicable move in LM: evaluate the whole neighbourhood again (finds nothing in a local optimum)
            EvaluateAll(AddImproving);
            justEvaluated = true;
        }
    }

    // The objective recomputed from scratch (the tracked one must match it after every applied move)
    public long RecomputeObjective()
    {
        long sum = 0;
        for (byte i = 0; i < upTo; i++)
        {
            sum += distanceMatrix.Distance(solution[i], solution.Successor(i)) + solution[i].Cost;
        }
        return sum;
    }

    private MoveState Check(Move m)
    {
        if (m.Kind == NodeExchange)
        {
            return position[m.D] < 0 && Edge(m.A, m.B) != 0 && Edge(m.B, m.C) != 0 ? MoveState.Apply : MoveState.Remove;
        }
        int first = Edge(m.A, m.B), second = Edge(m.C, m.D);
        if (first == 0 || second == 0)
        {
            return MoveState.Remove;
        }
        return first == second ? MoveState.Apply : MoveState.Keep;
    }

    // Evaluates every move of the current solution, also the edge exchanges with one edge relatively inverted
    private void EvaluateAll(Action<Move> consider)
    {
        for (byte i = 0; i < upTo; i++)
        {
            foreach (var u in masterArray)
            {
                if (position[u.Index] < 0)
                {
                    consider(Exchange(solution[i].Index, u.Index));
                }
            }
        }

        for (byte i = 0; i < upTo - 2; i++)
        {
            for (byte j = (byte)(i + 2); j < upTo; j++)
            {
                if (i == 0 && j == upTo - 1)
                {
                    continue; // the two edges would share node solution[0]
                }
                Node a = solution[i], an = solution.Successor(i), b = solution[j], bn = solution.Successor(j);
                consider(TwoEdges(a.Index, an.Index, b.Index, bn.Index));
                consider(TwoEdges(an.Index, a.Index, b.Index, bn.Index));
            }
        }
    }

    // After applying a move only the moves using a new edge or a node with new neighbours can be new
    private void EvaluateNew(Move applied)
    {
        int[] changed = applied.Kind == NodeExchange
            ? [applied.A, applied.D, applied.C]
            : [applied.A, applied.B, applied.C, applied.D];

        foreach (var v in changed)
        {
            foreach (var u in masterArray)
            {
                if (position[u.Index] < 0)
                {
                    AddImproving(Exchange(v, u.Index));
                }
            }
        }
        if (applied.Kind == NodeExchange)
        {
            // the removed node can now replace any selected node
            for (byte i = 0; i < upTo; i++)
            {
                AddImproving(Exchange(solution[i].Index, applied.B));
            }
        }

        // every new edge is v -> Next(v) for one of the changed nodes v (both directions relative to the other edge)
        foreach (var v in changed)
        {
            int vn = Next(v);
            for (byte i = 0; i < upTo; i++)
            {
                int x = solution[i].Index, xn = solution.Successor(i).Index;
                if (x == v || x == vn || xn == v || xn == vn)
                {
                    continue;
                }
                AddImproving(TwoEdges(v, vn, x, xn));
                AddImproving(TwoEdges(vn, v, x, xn));
            }
        }
    }

    private void AddImproving(Move m)
    {
        if (m.Delta >= 0)
        {
            return;
        }
        if (m.Kind == EdgeExchange)
        {
            // the same move has four notations (one per first node), keep the one starting with the smallest node
            // so that LM holds no duplicates
            int min = Math.Min(Math.Min(m.A, m.B), Math.Min(m.C, m.D));
            m = min == m.A ? m
                : min == m.B ? (m.Delta, m.Kind, m.B, m.A, m.D, m.C)
                : min == m.C ? (m.Delta, m.Kind, m.C, m.D, m.A, m.B)
                : (m.Delta, m.Kind, m.D, m.C, m.B, m.A);
        }
        moves.Add(m);
    }

    // Selected node v replaced by not selected node u
    private Move Exchange(int v, int u)
    {
        var at = (byte)position[v];
        int a = solution.Predecessor(at).Index, b = solution.Successor(at).Index;
        return ((int)solution.TestNodeExchange(at, masterArray[u], distanceMatrix), NodeExchange, Math.Min(a, b), v,
            Math.Max(a, b), u);
    }

    // Not through Path.TestEdgeSwap: the relatively inverted moves are not moves of the current path
    private Move TwoEdges(int a, int an, int b, int bn) =>
        (Distance(a, b) + Distance(an, bn) - Distance(a, an) - Distance(b, bn), EdgeExchange, a, an, b, bn);

    private void Apply(Move m)
    {
        objective += m.Delta;
        if (m.Kind == NodeExchange)
        {
            solution.NodeExchange((byte)m.B, (byte)m.D);
            position[m.D] = position[m.B];
            position[m.B] = -1;
            return;
        }

        // A -> B and C -> D: reverse B ... C, both reversed (B -> A and D -> C): reverse A ... D
        int first = Edge(m.A, m.B) == 1 ? position[m.A] : position[m.B],
            second = Edge(m.A, m.B) == 1 ? position[m.C] : position[m.D];
        solution.EdgeSwap(first, second);
        for (int k = Math.Min(first, second) + 1; k <= Math.Max(first, second); k++)
        {
            position[solution[(byte)k].Index] = k;
        }
    }

    // 1 = edge a -> b in the path direction, -1 = edge b -> a, 0 = no such edge
    private int Edge(int a, int b) =>
        position[a] < 0 || position[b] < 0 ? 0 : Next(a) == b ? 1 : Next(b) == a ? -1 : 0;

    private int Next(int v) => solution.Successor((byte)position[v]).Index;

    private int Distance(int a, int b) => (int)distanceMatrix.Distance(masterArray[a], masterArray[b]);
}