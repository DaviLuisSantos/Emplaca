using Emplaca.Core;

namespace Emplaca.Core.Tests;

public class ConfusionTableTests
{
    [Fact]
    public void Default_only_contains_cross_class_pairs()
    {
        foreach (var observed in PlateAlphabet.Symbols)
        {
            foreach (var (alternative, _) in ConfusionTable.Default.AlternativesFor(observed))
            {
                Assert.NotEqual(PlateAlphabet.IsLetter(observed), PlateAlphabet.IsLetter(alternative));
            }
        }
    }

    [Fact]
    public void Default_and_empty_are_read_only()
    {
        Assert.True(ConfusionTable.Default.IsReadOnly);
        Assert.True(ConfusionTable.Empty.IsReadOnly);
        Assert.Throws<InvalidOperationException>(() => ConfusionTable.Default.Add('K', '4', 0.1f));
    }

    [Fact]
    public void Clone_is_modifiable_and_independent()
    {
        var custom = ConfusionTable.Default.Clone().Add('K', '4', 0.1f);

        Assert.False(custom.IsReadOnly);
        Assert.Contains(custom.AlternativesFor('K'), e => e.Alternative == '4');
        Assert.Empty(ConfusionTable.Default.AlternativesFor('K'));
    }

    [Fact]
    public void Add_validates_arguments()
    {
        var table = new ConfusionTable();

        Assert.Throws<ArgumentException>(() => table.Add('A', 'A', 0.1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => table.Add('-', 'A', 0.1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => table.Add('A', '4', 0f));
        Assert.Throws<ArgumentOutOfRangeException>(() => table.Add('A', '4', 1f));

        table.Add('A', '4', 0.6f);
        Assert.Throws<ArgumentException>(() => table.Add('A', 'H', 0.5f)); // total would reach 1.1
    }

    [Fact]
    public void Custom_table_changes_text_decoding()
    {
        var decoder = new PlateDecoder(new PlateDecoderOptions
        {
            Confusions = ConfusionTable.Default.Clone().Add('K', '4', 0.1f),
        });

        Assert.False(new PlateDecoder().Decode("ABC1D2K").IsSuccess);
        Assert.Equal("ABC1D24", decoder.Decode("ABC1D2K").Plate!.Value.Value);
    }
}
