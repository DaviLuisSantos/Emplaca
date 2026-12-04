using Emplaca.Core;

namespace Emplaca.Core.Tests;

public class CharDistributionTests
{
    [Fact]
    public void FromProbabilities_normalizes()
    {
        var raw = new float[PlateAlphabet.Size];
        raw[PlateAlphabet.IndexOf('A')] = 2f;
        raw[PlateAlphabet.IndexOf('4')] = 2f;

        var d = CharDistribution.FromProbabilities(raw);

        Assert.Equal(0.5f, d.ProbabilityOf('A'), precision: 6);
        Assert.Equal(0.5f, d.ProbabilityOf('4'), precision: 6);
    }

    [Fact]
    public void FromProbabilities_copies_input()
    {
        var raw = new float[PlateAlphabet.Size];
        raw[0] = 1f;
        var d = CharDistribution.FromProbabilities(raw);
        raw[0] = 0f;

        Assert.Equal(1f, d[0]);
    }

    [Theory]
    [InlineData(35)]
    [InlineData(37)]
    public void FromProbabilities_rejects_wrong_size(int size)
    {
        Assert.Throws<ArgumentException>(() => CharDistribution.FromProbabilities(new float[size]));
    }

    [Fact]
    public void FromProbabilities_rejects_negative_nan_and_all_zero()
    {
        var negative = new float[PlateAlphabet.Size];
        negative[0] = -1f;
        negative[1] = 2f;
        var nan = new float[PlateAlphabet.Size];
        nan[0] = float.NaN;

        Assert.Throws<ArgumentException>(() => CharDistribution.FromProbabilities(negative));
        Assert.Throws<ArgumentException>(() => CharDistribution.FromProbabilities(nan));
        Assert.Throws<ArgumentException>(() => CharDistribution.FromProbabilities(new float[PlateAlphabet.Size]));
    }

    [Fact]
    public void FromObserved_spreads_mass_to_confusions()
    {
        var d = CharDistribution.FromObserved('0', ConfusionTable.Default);

        Assert.Equal(0.15f, d.ProbabilityOf('O'), precision: 6);
        Assert.Equal(0.05f, d.ProbabilityOf('Q'), precision: 6);
        Assert.Equal(0.05f, d.ProbabilityOf('D'), precision: 6);
        Assert.Equal(0.75f, d.ProbabilityOf('0'), precision: 6);
        Assert.Equal('0', d.Best().Symbol);
        Assert.Equal('O', d.BestIn(SlotKind.Letter).Symbol);
    }

    [Fact]
    public void FromObserved_is_case_insensitive()
    {
        Assert.Equal('B', CharDistribution.FromObserved('b', ConfusionTable.Default).Best().Symbol);
    }

    [Fact]
    public void FromObserved_rejects_symbols_outside_alphabet()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => CharDistribution.FromObserved('-', ConfusionTable.Default));
    }

    [Fact]
    public void BestIn_respects_slot_ranges()
    {
        var raw = new float[PlateAlphabet.Size];
        raw[PlateAlphabet.IndexOf('8')] = 0.7f;
        raw[PlateAlphabet.IndexOf('B')] = 0.2f;
        raw[PlateAlphabet.IndexOf('3')] = 0.1f;
        var d = CharDistribution.FromProbabilities(raw);

        Assert.Equal('8', d.BestIn(SlotKind.Digit).Symbol);
        Assert.Equal('B', d.BestIn(SlotKind.Letter).Symbol);
    }
}
