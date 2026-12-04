namespace Emplaca.Core;

/// <summary>
/// Visual confusions between letters and digits, used to turn plain-text OCR output into
/// soft per-character distributions. Each entry says: "when the OCR reads <c>observed</c>,
/// the true character is <c>alternative</c> with probability <c>weight</c>".
/// </summary>
public sealed class ConfusionTable
{
    private readonly Dictionary<char, List<(char Alternative, float Weight)>> _entries = [];
    private bool _isReadOnly;

    /// <summary>
    /// Default table for Brazilian plates (FE-Schrift and the legacy Mandatory font).
    /// Only cross-class pairs (letter ↔ digit) are listed, since those are the ones the
    /// positional constraints can resolve.
    /// </summary>
    public static ConfusionTable Default { get; } = new ConfusionTable()
        .AddSymmetric('O', '0', 0.15f)
        .AddSymmetric('Q', '0', 0.05f)
        .AddSymmetric('D', '0', 0.05f)
        .AddSymmetric('I', '1', 0.15f)
        .AddSymmetric('L', '1', 0.03f)
        .AddSymmetric('T', '1', 0.03f)
        .AddSymmetric('Z', '2', 0.10f)
        .AddSymmetric('E', '3', 0.03f)
        .AddSymmetric('A', '4', 0.05f)
        .AddSymmetric('S', '5', 0.10f)
        .AddSymmetric('G', '6', 0.08f)
        .AddSymmetric('T', '7', 0.05f)
        .AddSymmetric('B', '8', 0.10f)
        .AddSymmetric('G', '9', 0.03f)
        .Freeze();

    /// <summary>An empty table: plain-text decoding becomes strict (no substitutions).</summary>
    public static ConfusionTable Empty { get; } = new ConfusionTable().Freeze();

    /// <summary>True if the table can no longer be modified.</summary>
    public bool IsReadOnly => _isReadOnly;

    /// <summary>Returns a modifiable copy of this table (e.g. to extend <see cref="Default"/>).</summary>
    public ConfusionTable Clone()
    {
        var copy = new ConfusionTable();
        foreach (var (observed, list) in _entries) copy._entries[observed] = [.. list];
        return copy;
    }

    /// <summary>Makes the table read-only. Returns this instance.</summary>
    public ConfusionTable Freeze()
    {
        _isReadOnly = true;
        return this;
    }

    /// <summary>Adds a one-way confusion. Returns this instance for chaining.</summary>
    public ConfusionTable Add(char observed, char alternative, float weight)
    {
        if (_isReadOnly) throw new InvalidOperationException("This confusion table is read-only; use Clone() to get a modifiable copy.");
        observed = char.ToUpperInvariant(observed);
        alternative = char.ToUpperInvariant(alternative);
        if (PlateAlphabet.IndexOf(observed) < 0) throw new ArgumentOutOfRangeException(nameof(observed));
        if (PlateAlphabet.IndexOf(alternative) < 0) throw new ArgumentOutOfRangeException(nameof(alternative));
        if (observed == alternative) throw new ArgumentException("A character cannot be confused with itself.", nameof(alternative));
        if (weight is <= 0f or >= 1f) throw new ArgumentOutOfRangeException(nameof(weight), weight, "Weight must be in (0, 1).");

        if (!_entries.TryGetValue(observed, out var list))
        {
            list = [];
            _entries[observed] = list;
        }

        var total = weight;
        foreach (var (_, w) in list) total += w;
        if (total >= 1f) throw new ArgumentException($"Total confusion weight for '{observed}' must stay below 1.", nameof(weight));

        list.Add((alternative, weight));
        return this;
    }

    /// <summary>Adds the confusion in both directions with the same weight.</summary>
    public ConfusionTable AddSymmetric(char a, char b, float weight) => Add(a, b, weight).Add(b, a, weight);

    /// <summary>Alternatives for <paramref name="observed"/>; empty if none.</summary>
    public IReadOnlyList<(char Alternative, float Weight)> AlternativesFor(char observed) =>
        _entries.TryGetValue(char.ToUpperInvariant(observed), out var list) ? list : [];
}
