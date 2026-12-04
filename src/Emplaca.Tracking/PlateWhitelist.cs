using Emplaca.Core;

namespace Emplaca.Tracking;

/// <summary>A registered plate that matches a reading.</summary>
/// <param name="Registered">The plate as registered (not as read).</param>
/// <param name="Distance">Number of positions in which the read plate and the registered one differ (0 = same registration).</param>
/// <param name="Likelihood">Probability, under the recognizer's distributions, that the registered plate is what the camera saw.</param>
/// <param name="IsUnique">
/// True when no other registered plate is equally close: either it is the only candidate within range, or it is strictly closer
/// or at least ten times more likely than the runner-up. Gate logic should not act on a non-unique match.
/// </param>
public sealed record WhitelistMatch(LicensePlate Registered, int Distance, double Likelihood, bool IsUnique);

/// <summary>
/// A set of registered plates, matched against readings with an edit-distance tolerance for the characters the recognizer is
/// unsure about. Plates are compared by registration, so a legacy plate (ABC1234) matches its Mercosul conversion (ABC1C34) in
/// either direction.
/// </summary>
public sealed class PlateWhitelist
{
    private const double UniqueLikelihoodRatio = 10.0;

    private readonly List<(LicensePlate Plate, string Canonical)> _entries = [];

    /// <summary>Creates a whitelist from plate texts; invalid texts throw <see cref="FormatException"/>.</summary>
    public PlateWhitelist(IEnumerable<string> plates)
    {
        ArgumentNullException.ThrowIfNull(plates);
        foreach (var text in plates)
        {
            var plate = LicensePlate.Parse(text);
            _entries.Add((plate, plate.ToMercosul().Value));
        }
    }

    /// <summary>Number of registered plates.</summary>
    public int Count => _entries.Count;

    /// <summary>True when the exact registration (legacy or Mercosul form) is registered.</summary>
    public bool Contains(LicensePlate plate) => _entries.Any(e => e.Canonical == plate.ToMercosul().Value);

    /// <summary>
    /// Finds the registered plate closest to <paramref name="read"/> (a decoded plate), within <paramref name="maxDistance"/> differing
    /// positions. <paramref name="positions"/> (the distributions it was decoded from) is optional: it ranks candidates at the same
    /// distance by how plausible they are, and fills <see cref="WhitelistMatch.Likelihood"/>.
    /// </summary>
    public WhitelistMatch? Find(LicensePlate read, int maxDistance = 1, IReadOnlyList<CharDistribution>? positions = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxDistance);
        var readText = read.ToMercosul().Value;

        var candidates = new List<(LicensePlate Plate, int Distance, double Likelihood)>();
        foreach (var (plate, canonical) in _entries)
        {
            var distance = Distance(readText, canonical);
            if (distance <= maxDistance) candidates.Add((plate, distance, Likelihood(canonical, positions)));
        }
        if (candidates.Count == 0) return null;

        candidates.Sort(static (a, b) => a.Distance != b.Distance ? a.Distance.CompareTo(b.Distance) : b.Likelihood.CompareTo(a.Likelihood));
        var best = candidates[0];
        var unique = candidates.Count == 1
                     || candidates[1].Distance > best.Distance
                     || (positions is not null && best.Likelihood >= UniqueLikelihoodRatio * candidates[1].Likelihood);
        return new WhitelistMatch(best.Plate, best.Distance, best.Likelihood, unique);
    }

    /// <summary>Number of positions at which two Mercosul-form plates differ.</summary>
    internal static int Distance(string a, string b)
    {
        var distance = 0;
        for (var i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) distance++;
        }
        return distance;
    }

    /// <summary>
    /// Product of the per-position probabilities of <paramref name="canonical"/>. The 5th position of a Mercosul-form plate may
    /// have been printed as the legacy digit (A-J ↔ 0-9), so both spellings count.
    /// </summary>
    private static double Likelihood(string canonical, IReadOnlyList<CharDistribution>? positions)
    {
        if (positions is null || positions.Count != PlateFormats.Length) return 0;

        var likelihood = 1.0;
        for (var k = 0; k < canonical.Length; k++)
        {
            var p = (double)positions[k].ProbabilityOf(canonical[k]);
            if (k == 4 && canonical[k] is >= 'A' and <= 'J') p += positions[k].ProbabilityOf((char)('0' + (canonical[k] - 'A')));
            likelihood *= p;
        }
        return likelihood;
    }
}
