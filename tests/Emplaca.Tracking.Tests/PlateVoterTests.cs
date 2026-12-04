using Emplaca.Core;
using Emplaca.Tracking;

namespace Emplaca.Tracking.Tests;

public class PlateVoterTests
{
    private const string Truth = "ABC1D23";

    [Fact]
    public void Frames_that_doubt_different_characters_settle_the_plate_together()
    {
        // Frame 1 prefers D over B at position 1 (wrong); frame 2 prefers C over A... at position 0 is fine, so it doubts position 2.
        var first = TestData.Distributions(Truth, 0.97f, (1, 'D', 0.55f));   // B vs D: D slightly ahead of B? truth keeps 0.45
        var second = TestData.Distributions(Truth, 0.97f, (1, 'D', 0.30f));  // truth B at 0.70

        Assert.Equal("ADC1D23", new PlateDecoder().Decode(first).Text());

        var voter = new PlateVoter();
        voter.Add(first);
        voter.Add(second);

        Assert.Equal(Truth, voter.Decode().Text());
    }

    [Fact]
    public void Voting_beats_the_best_single_frame_when_each_is_unsure_somewhere_else()
    {
        var a = TestData.Distributions(Truth, 0.97f, (1, 'D', 0.55f), (5, '7', 0.20f));
        var b = TestData.Distributions(Truth, 0.97f, (1, 'D', 0.20f), (5, '7', 0.55f));
        var decoder = new PlateDecoder();

        Assert.NotEqual(Truth, decoder.Decode(a).Text());
        Assert.NotEqual(Truth, decoder.Decode(b).Text());

        var voter = new PlateVoter();
        voter.Add(a);
        voter.Add(b);
        Assert.Equal(Truth, voter.Decode().Text());
    }

    [Fact]
    public void One_confidently_wrong_frame_cannot_outvote_several_agreeing_ones()
    {
        var voter = new PlateVoter();
        for (var i = 0; i < 4; i++) voter.Add(TestData.Distributions(Truth, 0.97f, (1, 'D', 0.04f)));
        voter.Add(TestData.Distributions("ADC1D23", 0.97f)); // sure of a wrong B -> D

        Assert.Equal(Truth, voter.Decode().Text());
    }

    [Fact]
    public void Confidence_is_capped_so_correlated_frames_do_not_make_it_overconfident()
    {
        static double Probability(int frames)
        {
            var voter = new PlateVoter(options: new VotingOptions { MaxEffectiveFrames = 3f });
            for (var i = 0; i < frames; i++) voter.Add(TestData.Distributions(Truth, 0.6f));
            return voter.Combined[0].ProbabilityOf('A');
        }

        Assert.True(Probability(3) > Probability(1));
        Assert.Equal(Probability(3), Probability(30), precision: 5);
    }

    [Fact]
    public void A_single_frame_is_returned_unchanged()
    {
        var single = TestData.Distributions(Truth, 0.8f);
        var voter = new PlateVoter();
        voter.Add(single);

        for (var k = 0; k < single.Length; k++)
        {
            foreach (var symbol in PlateAlphabet.Symbols) Assert.Equal(single[k].ProbabilityOf(symbol), voter.Combined[k].ProbabilityOf(symbol), tolerance: 0.001f);
        }
    }

    [Fact]
    public void Weights_decide_who_wins_a_disagreement()
    {
        static string Vote(float weightOfD)
        {
            var voter = new PlateVoter(options: new VotingOptions { MaxEffectiveFrames = 100f });
            voter.Add(TestData.Distributions(Truth, 0.97f, (1, 'D', 0.04f)), 1f);
            voter.Add(TestData.Distributions("ADC1D23", 0.9f), weightOfD);
            return voter.Decode().Text();
        }

        Assert.Equal(Truth, Vote(0.2f));
        Assert.Equal("ADC1D23", Vote(3f));
    }

    [Fact]
    public void Zero_weight_frames_are_ignored()
    {
        var voter = new PlateVoter();
        voter.Add(TestData.Distributions("XYZ9876"), 0f);

        Assert.Equal(0, voter.Frames);
        Assert.Empty(voter.Combined);
    }

    [Fact]
    public void Empty_voter_fails_to_decode_instead_of_throwing()
    {
        var result = new PlateVoter().Decode();

        Assert.False(result.IsSuccess);
        Assert.Equal(DecodeStatus.WrongLength, result.Status);
    }

    [Fact]
    public void Bad_input_is_rejected()
    {
        var voter = new PlateVoter();

        Assert.Throws<ArgumentException>(() => voter.Add(TestData.Distributions("ABC")));
        Assert.Throws<ArgumentOutOfRangeException>(() => voter.Add(TestData.Distributions(Truth), -1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => new PlateVoter(options: new VotingOptions { MaxEffectiveFrames = 0 }));
    }
}
