using Emplaca.Core;

namespace Emplaca.Core.Tests;

/// <summary>Decoding per-position probability distributions (recognizers that expose softmax outputs).</summary>
public class PlateDecoderDistributionTests
{
    private readonly PlateDecoder _decoder = new();

    /// <summary>Builds a distribution with the given symbol weights; the remainder is spread uniformly.</summary>
    private static CharDistribution Dist(params (char Symbol, float P)[] weights)
    {
        var probabilities = new float[PlateAlphabet.Size];
        var assigned = 0f;
        foreach (var (symbol, p) in weights)
        {
            probabilities[PlateAlphabet.IndexOf(symbol)] = p;
            assigned += p;
        }
        var rest = (1f - assigned) / (PlateAlphabet.Size - weights.Length);
        for (var i = 0; i < probabilities.Length; i++)
        {
            if (probabilities[i] == 0f) probabilities[i] = rest;
        }
        return CharDistribution.FromProbabilities(probabilities);
    }

    private static CharDistribution Sure(char symbol) => Dist((symbol, 0.97f));

    private static CharDistribution[] Plate(string text) => [.. text.Select(Sure)];

    [Fact]
    public void Confident_positions_decode_directly()
    {
        var result = _decoder.Decode(Plate("BRA2E19"));

        Assert.Equal("BRA2E19", result.Plate!.Value.Value);
        Assert.Equal(PlateFormat.Mercosul, result.Plate.Value.Format);
        Assert.True(result.Best!.JointProbability > 0.75);
    }

    [Fact]
    public void Second_choice_is_used_when_top_choice_violates_slot()
    {
        var positions = Plate("ABC1234");
        positions[0] = Dist(('0', 0.6f), ('O', 0.35f)); // recognizer prefers '0' in a letter slot

        var result = _decoder.Decode(positions);

        Assert.Equal("OBC1234", result.Plate!.Value.Value);
        Assert.Equal(new[] { 0 }, result.Best!.CorrectedPositions);
        Assert.Equal(0.35f, result.Best.CharConfidences[0], precision: 3);
    }

    [Fact]
    public void Format_is_chosen_by_position_4_probabilities()
    {
        var positions = Plate("ABC1234");

        positions[4] = Dist(('2', 0.55f), ('Z', 0.40f));
        Assert.Equal("ABC1234", _decoder.Decode(positions).Plate!.Value.Value);

        positions[4] = Dist(('2', 0.40f), ('Z', 0.55f));
        Assert.Equal("ABC1Z34", _decoder.Decode(positions).Plate!.Value.Value);
    }

    [Fact]
    public void Format_confidence_reflects_competing_formats()
    {
        var positions = Plate("ABC1234");
        positions[4] = Dist(('2', 0.5f), ('Z', 0.5f));

        var result = _decoder.Decode(positions);

        Assert.Equal(2, result.Candidates.Count);
        Assert.Equal(0.5, result.FormatConfidence, precision: 3);
    }

    [Fact]
    public void Candidates_below_min_char_confidence_are_dropped()
    {
        var positions = Plate("ABC1234");
        // Letter mass at position 4 is spread uniformly (~0.0003 each), below the 0.001 default floor.
        positions[4] = Dist(('2', 0.99f));

        var result = _decoder.Decode(positions);

        Assert.Single(result.Candidates);
        Assert.Equal(PlateFormat.Legacy, result.Plate!.Value.Format);
    }

    [Fact]
    public void Wrong_number_of_positions_fails()
    {
        Assert.Equal(DecodeStatus.WrongLength, _decoder.Decode(Plate("ABC123")).Status);
        Assert.Equal(DecodeStatus.WrongLength, _decoder.Decode(Plate("ABC12345")).Status);
    }

    [Fact]
    public void Null_position_throws()
    {
        var positions = Plate("ABC1234");
        positions[3] = null!;
        Assert.Throws<ArgumentException>(() => _decoder.Decode(positions));
    }
}
