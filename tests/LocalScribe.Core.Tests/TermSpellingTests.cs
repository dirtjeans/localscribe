using LocalScribe.Core.Transcription;
using Xunit;

namespace LocalScribe.Core.Tests;

/// <summary>
/// Spelling names the user's way: it must catch what was misheard, and above all leave alone
/// everything that was not, since a wrong change reads as though it was said.
/// </summary>
public class TermSpellingTests
{
    private static readonly string[] Terms =
    [
        "Illumio", "Illumio Core", "John Kindervag", "Trupti Shiralkar", "Michael Adjei", "Gary Barlet",
        "Theresa Payton", "BlackCat", "Black Hat", "CNAPP", "Illumineer",
        "Erik Jacobsen",
    ];

    // What a recogniser's vocabulary holds whole, as far as these sentences go.
    private static readonly HashSet<string> Ordinary = new(
        ("a the and is at said met to with we saw core black hat talked work for customer way "
            + "john michael gary mike eric there one").Split(' '),
        StringComparer.OrdinalIgnoreCase);

    private static string Spell(params string[] lines)
    {
        TranscriptSegment[] segments = [.. lines.Select((line, i) => new TranscriptSegment(line, i, i + 1))];
        var fixes = new TermSpelling(Terms, Ordinary.Contains).FixesFor(segments);

        return string.Join(" | ", new WordCorrections().Apply(segments, fixes).Shown.Select(s => s.Text));
    }

    [Theory]
    [InlineData("We met John Kindervog.", "We met John Kindervag.")]
    [InlineData("We met John Kinderbach, and", "We met John Kindervag, and")]
    [InlineData("We met Trupti Sheralkar.", "We met Trupti Shiralkar.")]
    [InlineData("the work at Lumio is", "the work at Illumio is")]
    [InlineData("We met Eric Jacobson.", "We met Erik Jacobsen.")]
    [InlineData("John Kinder Vog said", "John Kindervag said")]
    public void ANameSpelledByEarIsPutRight(string heard, string expected) =>
        Assert.Equal(expected, Spell(heard));

    [Fact]
    public void APossessiveStays() =>
        Assert.Equal("Kindervag's work", Spell("Kindervog's work"));

    [Fact]
    public void AnArticleBesideTheNameIsNotSwallowed() =>
        Assert.Equal("a Illumio customer", Spell("a Lumio customer"));

    [Theory]
    [InlineData("We saw Black Hat.")]
    [InlineData("We met John Kindervag at Illumio.")]
    [InlineData("the Illumineers said")]
    public void WhatTheListAlreadySpellsIsRight(string heard) => Assert.Equal(heard, Spell(heard));

    [Fact]
    public void AnOrdinaryWordIsNotAName() =>
        Assert.Equal("We met wayward kindervogs", Spell("We met wayward kindervogs"));

    [Fact]
    public void AnAddressIsNotAMisspelling() =>
        Assert.Equal("We saw Lumio.com", Spell("We saw Lumio.com"));

    [Fact]
    public void InitialsAreNotAMisheardName() =>
        Assert.Equal("the ISSA said", Spell("the ISSA said"));

    [Fact]
    public void InitialsCanBeMistakenForOtherInitials() =>
        Assert.Equal("the CNAPP is", Spell("the CNAP is"));

    [Fact]
    public void ASurnameAloneNeedsTheWholeNameInTheRecording()
    {
        // Close, and on its own, which is what a stranger's surname looks like.
        Assert.Equal("Troupti said", Spell("Troupti said"));
        Assert.Equal("Trupti Shiralkar is | Trupti said", Spell("Trupti Sheralkar is", "Troupti said"));
    }

    [Fact]
    public void ADifferentNameIsLeftAloneEvenWhenTheListedPersonIsThere() =>
        Assert.Equal("Gary Barlet met Barnett", Spell("Gary Barlet met Barnett"));

    [Fact]
    public void ANameCutByASegmentIsStillFound() =>
        Assert.Equal("We met John Kindervag | said", Spell("We met John", "Kindervog said"));

    [Fact]
    public void ANameDoesNotRunAcrossASentence() =>
        Assert.Equal("We met John. Vogue", Spell("We met John. Vogue"));

    [Fact]
    public void TheUsersOwnCorrectionHasTheLastWord()
    {
        TranscriptSegment[] segments = [new("We met John Kindervog.", 0, 1)];
        var fixes = new TermSpelling(Terms, Ordinary.Contains).FixesFor(segments);
        var corrections = new WordCorrections();
        corrections.Everywhere("Kindervag", "Kindervog");

        Assert.Equal("We met John Kindervog.", corrections.Apply(segments, fixes).Shown[0].Text);
    }

    [Fact]
    public void AnEmptyListChangesNothing() =>
        Assert.Empty(new TermSpelling([], _ => false).FixesFor([new("John Kindervog", 0, 1)]));

    [Fact]
    public void AListIsOneTermToALineWithNotesLeftOut() =>
        Assert.Equal(["Illumio", "John Kindervag"], TermSpelling.Parse("# People\r\n\r\n Illumio \rJohn Kindervag\nIllumio"));

    [Fact]
    public void TheListAndItsSwitchAreKept()
    {
        var path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName(), "terms.txt");

        try
        {
            Assert.Empty(TermSpelling.Read(path));
            Assert.True(TermSpelling.ReadOn(path));

            Assert.True(TermSpelling.Write(path, "# People\nIllumio", on: false));

            Assert.Equal("# People\nIllumio", TermSpelling.Read(path));
            Assert.False(TermSpelling.ReadOn(path));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(path)!, recursive: true);
        }
    }
}
