namespace EvoToolbox.Algorithms;

// State of a local search move against the current solution
public enum MoveState
{
    Remove, // the move is no longer applicable
    Apply,  // the move improves the solution
    Keep    // the edges exist but in a different relative direction, browse further
}