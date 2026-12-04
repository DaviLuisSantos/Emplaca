namespace Emplaca.Core;

/// <summary>
/// Probability distribution over <see cref="PlateAlphabet"/> for a single plate position.
/// This is the model-independent contract between any recognizer and the <see cref="PlateDecoder"/>.
/// </summary>
public sealed class CharDistribution
{
    private readonly float[] _probabilities;

    private CharDistribution(float[] probabilities) => _probabilities = probabilities;

    /// <summary>
    /// Builds a distribution from raw scores in <see cref="PlateAlphabet"/> order.
    /// Values must be non-negative and are re-normalized to sum to 1 (so a softmax slice that
    /// excluded the CTC blank can be passed directly).
    /// </summary>
    public static CharDistribution FromProbabilities(ReadOnlySpan<float> probabilities)
    {
        if (probabilities.Length != PlateAlphabet.Size)
        {
            throw new ArgumentException($"Expected {PlateAlphabet.Size} probabilities, got {probabilities.Length}.", nameof(probabilities));
        }

        var sum = 0f;
        foreach (var p in probabilities)
        {
            if (float.IsNaN(p) || p < 0f) throw new ArgumentException("Probabilities must be non-negative numbers.", nameof(probabilities));
            sum += p;
        }
        if (sum <= 0f) throw new ArgumentException("Probabilities must not all be zero.", nameof(probabilities));

        var copy = new float[PlateAlphabet.Size];
        for (var i = 0; i < copy.Length; i++) copy[i] = probabilities[i] / sum;
        return new CharDistribution(copy);
    }

    /// <summary>
    /// Builds a soft distribution from a single observed character: the observed symbol keeps
    /// <c>1 - Σ weights</c> and each visual confusion from <paramref name="confusions"/> gets its weight.
    /// </summary>
    public static CharDistribution FromObserved(char observed, ConfusionTable confusions)
    {
        ArgumentNullException.ThrowIfNull(confusions);
        var index = PlateAlphabet.IndexOf(observed);
        if (index < 0) throw new ArgumentOutOfRangeException(nameof(observed), observed, "Character is not in the plate alphabet.");

        var probabilities = new float[PlateAlphabet.Size];
        var remaining = 1f;
        foreach (var (alternative, weight) in confusions.AlternativesFor(observed))
        {
            probabilities[PlateAlphabet.IndexOf(alternative)] += weight;
            remaining -= weight;
        }
        probabilities[index] += remaining;
        return new CharDistribution(probabilities);
    }

    /// <summary>Probability of the symbol at <paramref name="index"/> in <see cref="PlateAlphabet"/>.</summary>
    public float this[int index] => _probabilities[index];

    /// <summary>Probability of <paramref name="c"/>; 0 if it is not in the alphabet.</summary>
    public float ProbabilityOf(char c)
    {
        var index = PlateAlphabet.IndexOf(c);
        return index < 0 ? 0f : _probabilities[index];
    }

    /// <summary>The most likely symbol, regardless of position constraints.</summary>
    public (char Symbol, float Probability) Best() => BestInRange(0, PlateAlphabet.Size);

    /// <summary>The most likely symbol among those allowed by <paramref name="slot"/>.</summary>
    public (char Symbol, float Probability) BestIn(SlotKind slot)
    {
        var (start, end) = PlateAlphabet.RangeOf(slot);
        return BestInRange(start, end);
    }

    private (char Symbol, float Probability) BestInRange(int start, int end)
    {
        var bestIndex = start;
        for (var i = start + 1; i < end; i++)
        {
            if (_probabilities[i] > _probabilities[bestIndex]) bestIndex = i;
        }
        return (PlateAlphabet.CharAt(bestIndex), _probabilities[bestIndex]);
    }
}
