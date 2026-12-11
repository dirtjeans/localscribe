namespace LocalScribe.Core.Transcription;

/// <summary>
/// Puts right the names on the user's list that the transcriber spelled by ear.
/// <para>
/// Works on the finished words alone, so it costs a run nothing. Showing Whisper the list instead
/// fixes slightly more, but only by reading windows twice, which added 43% to its time (see
/// docs/model-trials.md).
/// </para>
/// <para>
/// A wrong change is worse than a missed one, because it reads as though it was said. So a word is
/// only touched when all of this holds: it is capitalised, as the transcriber writes names; the
/// recogniser's vocabulary does not hold it whole, as it does ordinary words; nothing on the list
/// already spells it; and it sounds nearly the same as a term.
/// </para>
/// </summary>
public sealed class TermSpelling
{
    /// <summary>
    /// How alike two spellings must sound. Over 100 minutes of recordings the least alike right
    /// match scored 0.82, and the most alike wrong one the other rules let through 0.76.
    /// </summary>
    public const double Cutoff = 0.80;

    /// <summary>
    /// How alike one name of a person's has to sound, used alone, when the whole name is in the
    /// recording too. A colleague's surname is close to many strangers': "Barnett" is not "Barlet".
    /// </summary>
    public const double PartCutoff = 0.85;

    /// <summary>The same when nothing else in the recording says the person was meant.</summary>
    public const double LonePartCutoff = 0.95;

    /// <summary>Below this many letters, near misses are everywhere: "Conti" and "Count".</summary>
    private const int ShortestTerm = 5;

    /// <summary>A name used alone has less around it to say which name it is.</summary>
    private const int ShortestPart = 6;

    /// <param name="Wrong">The words as the transcriber wrote them, without punctuation.</param>
    /// <param name="Right">The same words as the list spells them.</param>
    /// <param name="Score">How alike they sound, from 0 to 1.</param>
    public sealed record Fix(string Wrong, string Right, double Score);

    /// <param name="PartOf">The whole term's letters, when this is one name out of it.</param>
    private sealed record Target(string Right, string[] Words, string? PartOf = null);

    private readonly List<Target> _targets = [];
    private readonly HashSet<string> _right = new(StringComparer.Ordinal);
    private readonly Func<string, bool> _knowsWhole;
    private readonly int _longest;

    // The transcript is rebuilt with every window that lands, and mostly says what it said before.
    private readonly Dictionary<string, IReadOnlyList<(Fix Fix, string? PartOf)>> _judged = new(StringComparer.Ordinal);
    private readonly Dictionary<string, bool> _suspect = new(StringComparer.Ordinal);

    /// <param name="terms">The user's list.</param>
    /// <param name="knowsWhole">True for a word the recogniser's vocabulary holds in one piece.</param>
    public TermSpelling(IEnumerable<string> terms, Func<string, bool> knowsWhole)
    {
        ArgumentNullException.ThrowIfNull(terms);
        _knowsWhole = knowsWhole ?? throw new ArgumentNullException(nameof(knowsWhole));

        foreach (var term in terms)
        {
            var spelled = term.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            var words = spelled.Select(Letters).ToArray();

            _right.Add(string.Concat(words));
            _right.UnionWith(words);

            if (words.Sum(word => word.Length) >= ShortestTerm)
            {
                _targets.Add(new Target(string.Join(' ', spelled), words));
                _longest = Math.Max(_longest, words.Length);
            }

            // People are mostly called by one name, so each long one counts alone too.
            for (var i = 0; words.Length > 1 && i < words.Length; i++)
            {
                if (words[i].Length >= ShortestPart)
                {
                    _targets.Add(new Target(spelled[i], [words[i]], string.Concat(words)));
                }
            }
        }
    }

    /// <summary>What to change in a transcript, each wrong spelling once.</summary>
    public IReadOnlyList<Fix> FixesFor(IReadOnlyList<TranscriptSegment> segments)
    {
        ArgumentNullException.ThrowIfNull(segments);

        if (_targets.Count == 0)
        {
            return [];
        }

        var words = segments
            .SelectMany(segment => segment.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            .ToArray();
        var cores = words.Select(WordCorrections.CoreOf).ToArray();
        var found = new List<(int At, int Count, Fix Fix, string? PartOf)>();

        for (var at = 0; at < words.Length; at++)
        {
            var suspect = false;

            for (var count = 1; count <= _longest + 1 && at + count <= words.Length; count++)
            {
                // A name does not run from one sentence into the next, or across a comma.
                if (count > 1 && char.IsPunctuation(words[at + count - 2][^1]))
                {
                    break;
                }

                suspect |= IsSuspect(cores[at + count - 1]);

                if (suspect)
                {
                    foreach (var (fix, partOf) in Judge(cores[at..(at + count)]))
                    {
                        found.Add((at, count, fix, partOf));
                    }
                }
            }
        }

        // Whole names in the recording, spelled right or about to be, vouch for a part used alone.
        var named = found.Where(f => f.PartOf is null).Select(f => Letters(f.Fix.Right)).ToHashSet(StringComparer.Ordinal);
        var letters = cores.Select(Letters).ToArray();

        foreach (var whole in found.Where(f => f.PartOf is not null).Select(f => f.PartOf!).Distinct().ToList())
        {
            if (!named.Contains(whole) && Says(letters, whole))
            {
                named.Add(whole);
            }
        }

        found.RemoveAll(f => f.PartOf is { } whole
            && f.Fix.Score < (named.Contains(whole) ? PartCutoff : LonePartCutoff));

        // The best reading of a stretch wins it, and a whole name beats part of one however well
        // the part scores, or "Eric Jacobson" would come out as "Eric Jacobsen", half right.
        var taken = new bool[words.Length];
        var fixes = new List<Fix>();

        foreach (var (at, count, fix, _) in found
            .OrderBy(f => f.PartOf is not null)
            .ThenByDescending(f => f.Fix.Score)
            .ThenByDescending(f => f.Count))
        {
            if (!taken.AsSpan(at, count).Contains(true))
            {
                taken.AsSpan(at, count).Fill(true);
                fixes.Add(fix);
            }
        }

        return [.. fixes.DistinctBy(fix => fix.Wrong)];
    }

    /// <summary>True when consecutive words spell this, letter for letter.</summary>
    private static bool Says(string[] letters, string whole)
    {
        for (var at = 0; at < letters.Length; at++)
        {
            var said = 0;

            for (var i = at; i < letters.Length && said < whole.Length; i++)
            {
                if (string.CompareOrdinal(whole, said, letters[i], 0, letters[i].Length) != 0)
                {
                    break;
                }

                said += letters[i].Length;
            }

            if (said == whole.Length)
            {
                return true;
            }
        }

        return false;
    }

    private bool IsSuspect(string word)
    {
        if (!_suspect.TryGetValue(word, out var suspect))
        {
            // "Illumio.com" is an address, not a misspelling, so only what can be a word counts.
            suspect = word.Length > 0
                && char.IsUpper(word[0])
                && word.All(c => char.IsLetterOrDigit(c) || c is '-' or '\'' or '\u2019')
                && !IsRight(Letters(word))
                && !_knowsWhole(word);
            _suspect[word] = suspect;
        }

        return suspect;
    }

    /// <summary>Spelled as the list has it, or that with an ending on: "Illumineers".</summary>
    private bool IsRight(string letters) =>
        _right.Contains(letters)
        || (letters.Length > ShortestTerm && letters[^1] == 's' && _right.Contains(letters[..^1]));

    /// <summary>The best whole term and the best single name these words could be, if any.</summary>
    private IReadOnlyList<(Fix Fix, string? PartOf)> Judge(string[] heard)
    {
        var key = string.Join(' ', heard);

        if (_judged.TryGetValue(key, out var known))
        {
            return known;
        }

        (Fix Fix, string? PartOf)? whole = null;
        var parts = new List<(Fix Fix, string? PartOf)>();

        if (!IsRight(Letters(key)))
        {
            foreach (var target in _targets)
            {
                var score = Score(heard, target);

                if (score < Cutoff)
                {
                    continue;
                }

                if (target.PartOf is not null)
                {
                    parts.Add((new Fix(key, target.Right, score), target.PartOf));
                }
                else if (score > (whole?.Fix.Score ?? 0))
                {
                    whole = (new Fix(key, target.Right, score), null);
                }
            }
        }

        return _judged[key] = whole is { } best ? [best, .. parts] : parts;
    }

    private static double Score(string[] heard, Target target)
    {
        // Parts are matched word for word; a whole term may have been cut in two, or run together.
        if (Math.Abs(heard.Length - target.Words.Length) > (target.PartOf is null ? 1 : 0))
        {
            return 0;
        }

        // Words already right are set aside, so the half of a name that was heard correctly does
        // not vouch for the half that was not.
        var left = heard.ToList();
        var rest = new List<string>();

        foreach (var word in target.Words)
        {
            var at = left.FindIndex(l => Letters(l) == word);

            if (at < 0)
            {
                rest.Add(word);
            }
            else
            {
                left.RemoveAt(at);
            }
        }

        if (left.Count == 0 || rest.Sum(word => word.Length) < ShortestTerm)
        {
            return 0;
        }

        // Every word replaced has to look like part of a name. "the ISSA" sounds like "Theresa",
        // and "a Lumio" like "Illumio", and taking either would lose an ordinary word.
        if (left.Any(word => !char.IsUpper(word.FirstOrDefault())))
        {
            return 0;
        }

        // Initials are said as letters, so they are only ever a mistake for other initials.
        if (left.Any(word => word.Length > 1 && !word.Any(char.IsLower)) && target.Right.Any(char.IsLower))
        {
            return 0;
        }

        return Alike(string.Concat(left.Select(Letters)), string.Concat(rest), Cutoff);
    }

    /// <summary>
    /// How alike two spellings sound, from 0 to 1: edit distance, where a vowel for a vowel or a
    /// consonant for its neighbour costs less than a full edit, because those are the mistakes of
    /// something that heard the name rather than read it.
    /// </summary>
    /// <param name="a">One spelling, in lower case.</param>
    /// <param name="b">The other.</param>
    /// <param name="atLeast">A score below this may be returned as any score below it.</param>
    public static double Alike(string a, string b, double atLeast = 0)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);

        (a, b) = (Undouble(a), Undouble(b));

        if (a.Length == 0 || b.Length == 0)
        {
            return 0;
        }

        // Letters that have no partner each cost a full edit, so the lengths alone often settle it.
        var most = Math.Max(a.Length, b.Length);
        var bound = 1 - (Math.Abs(a.Length - b.Length) / (double)most);

        if (bound < atLeast)
        {
            return bound;
        }

        Span<double> row = stackalloc double[b.Length + 1];

        for (var j = 0; j <= b.Length; j++)
        {
            row[j] = j;
        }

        for (var i = 1; i <= a.Length; i++)
        {
            var diagonal = row[0];
            row[0] = i;

            for (var j = 1; j <= b.Length; j++)
            {
                var above = row[j];
                row[j] = Math.Min(Math.Min(above + 1, row[j - 1] + 1), diagonal + Swap(a[i - 1], b[j - 1]));
                diagonal = above;
            }
        }

        return 1 - (row[b.Length] / most);
    }

    private static readonly string[] SoundSets = ["aeiouy", "ckgqx", "bpvfw", "dt", "szcx", "mn", "lr", "jg"];

    private static double Swap(char x, char y)
    {
        if (x == y)
        {
            return 0;
        }

        foreach (var set in SoundSets)
        {
            if (set.Contains(x) && set.Contains(y))
            {
                return 0.4;
            }
        }

        return 1;
    }

    private static string Undouble(string text)
    {
        for (var i = 1; i < text.Length; i++)
        {
            if (text[i] == text[i - 1])
            {
                return new([.. text.Where((c, at) => at == 0 || text[at - 1] != c)]);
            }
        }

        return text;
    }

    private static string Letters(string word) =>
        new([.. word.ToLowerInvariant().Where(char.IsLetterOrDigit)]);

    /// <summary>A list as text: one term to a line, blank lines and # notes left out.</summary>
    public static IReadOnlyList<string> Parse(string text)
    {
        ArgumentNullException.ThrowIfNull(text);

        return
        [
            .. text.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Where(line => line[0] != '#')
                .Distinct(StringComparer.Ordinal),
        ];
    }

    /// <summary>Where the list is kept: beside the user's other choices.</summary>
    public static string DefaultPath =>
        Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "LocalScribe",
            "terms.txt");

    /// <summary>The saved list as typed, notes and all, or nothing when there is none.</summary>
    public static string Read(string path)
    {
        try
        {
            return File.Exists(path) ? File.ReadAllText(path) : string.Empty;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return string.Empty;
        }
    }

    /// <summary>Whether the list is switched on. It is, until somebody switches it off.</summary>
    public static bool ReadOn(string path) => Read(SwitchBeside(path)).Trim() != "off";

    private static string SwitchBeside(string path) => Path.ChangeExtension(path, ".switch.txt");

    /// <summary>Saves the list as typed, and whether it is switched on.</summary>
    /// <returns>False when it could not be written, so the window can say so: a list is work.</returns>
    public static bool Write(string path, string text, bool on = true)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, text);
            File.WriteAllText(SwitchBeside(path), on ? "on" : "off");
            return true;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }
}
