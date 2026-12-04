// The smallest test that proves the route: the LIVE TPoseSolver, compiled
// and run by the Unity editor's own Test Framework (EditMode), no
// standalone executable anywhere (Smart App Control blocked the Git-sh
// launched tpose_reference.exe, CodeIntegrity 3077/3118, 2026-09-28 23:41).
using AvatarFactory;
using NUnit.Framework;

public class RouteProbeTests
{
    [Test]
    public void ChiralityFollowsTheMeasuredLeftSign()
    {
        Assert.AreEqual(-1f, TPoseSolver.Chirality("Left", 1f));
        Assert.AreEqual(1f, TPoseSolver.Chirality("Left", -1f));
    }
}
