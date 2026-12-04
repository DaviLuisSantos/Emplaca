using Emplaca.Core;
using Emplaca.Tracking;
using static Emplaca.Tracking.Tests.TestData;

namespace Emplaca.Tracking.Tests;

public class PlateWhitelistTests
{
    private static LicensePlate Plate(string text) => LicensePlate.Parse(text);

    [Fact]
    public void Exact_registration_matches_at_distance_zero()
    {
        var whitelist = new PlateWhitelist(["ABC1D23", "XYZ-9876"]);

        var match = whitelist.Find(Plate("XYZ9876"), maxDistance: 0);

        Assert.Equal(("XYZ9876", 0, true), (match!.Registered.Value, match.Distance, match.IsUnique));
    }

    [Fact]
    public void Legacy_and_mercosul_forms_of_one_registration_match_in_both_directions()
    {
        var legacyRegistered = new PlateWhitelist(["ABC1234"]);
        var mercosulRegistered = new PlateWhitelist(["ABC1C34"]);

        Assert.Equal(0, legacyRegistered.Find(Plate("ABC1C34"), 0)!.Distance);
        Assert.Equal(0, mercosulRegistered.Find(Plate("ABC1234"), 0)!.Distance);
        Assert.True(legacyRegistered.Contains(Plate("ABC1C34")));
        Assert.Equal("ABC1234", legacyRegistered.Find(Plate("ABC1C34"), 0)!.Registered.Value); // reported as registered
    }

    [Fact]
    public void A_one_character_misread_is_matched_within_the_tolerance_only()
    {
        var whitelist = new PlateWhitelist(["ABC1D23"]);

        Assert.Equal(1, whitelist.Find(Plate("ABC1D28"), maxDistance: 1)!.Distance);
        Assert.Null(whitelist.Find(Plate("ABC1D28"), maxDistance: 0));
        Assert.Null(whitelist.Find(Plate("ABX1D28"), maxDistance: 1));
    }

    [Fact]
    public void Unknown_plates_do_not_match()
    {
        Assert.Null(new PlateWhitelist(["ABC1D23"]).Find(Plate("QWE7R89")));
        Assert.Null(new PlateWhitelist([]).Find(Plate("ABC1D23")));
    }

    [Fact]
    public void Two_equally_close_registrations_are_not_unique()
    {
        var whitelist = new PlateWhitelist(["ABC1D23", "ABC1D24"]);

        var match = whitelist.Find(Plate("ABC1D28"), maxDistance: 1);

        Assert.NotNull(match);
        Assert.False(match.IsUnique);
    }

    [Fact]
    public void A_strictly_closer_registration_wins_and_is_unique()
    {
        var whitelist = new PlateWhitelist(["ABC1D23", "ABC1D99"]);

        var match = whitelist.Find(Plate("ABC1D23"), maxDistance: 2);

        Assert.Equal(("ABC1D23", 0, true), (match!.Registered.Value, match.Distance, match.IsUnique));
    }

    [Fact]
    public void Distributions_break_ties_between_equally_close_registrations()
    {
        var whitelist = new PlateWhitelist(["ABC1D23", "ABC1D24"]);
        var read = Plate("ABC1D28"); // both registrations are one character away
        var positions = Distributions("ABC1D23", 0.97f, (6, '8', 0.3f)); // but the recognizer saw '3' as likelier than '4'

        var match = whitelist.Find(read, 1, positions);

        Assert.Equal("ABC1D23", match!.Registered.Value);
        Assert.True(match.IsUnique);
        Assert.True(match.Likelihood > 0);
    }

    [Fact]
    public void The_fifth_position_counts_both_spellings_in_the_likelihood()
    {
        var whitelist = new PlateWhitelist(["ABC1D23"]);
        // The recognizer saw the legacy digit '3' where the Mercosul form has 'D' (D = 3).
        var positions = Distributions("ABC1323", 0.97f);

        var match = whitelist.Find(Plate("ABC1323"), 0, positions);

        Assert.True(match!.Likelihood > 0.5);
    }

    [Fact]
    public void Invalid_registrations_are_rejected_when_building()
    {
        Assert.Throws<FormatException>(() => new PlateWhitelist(["ABC123"]));
    }

    [Fact]
    public void Count_reports_the_registrations()
    {
        Assert.Equal(2, new PlateWhitelist(["ABC1D23", "XYZ9876"]).Count);
    }
}
