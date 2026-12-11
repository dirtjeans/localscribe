using System.Diagnostics;
using LocalScribe.Core.Archive;
using LocalScribe.Core.Transcription;

namespace LocalScribe.Doctor;

/// <summary>
/// Implements <c>--check-terms &lt;file&gt;</c>: what the names list would change in a transcript, and
/// how long working that out takes. Takes text as well as an archive, because what matters is the
/// words, and a wrong change is easiest to find by running it over a lot of them.
/// </summary>
internal static class CheckTermsCommand
{
    public static int Run(string path, string termsPath, string modelRoot)
    {
        var vocabulary = Directory.Exists(modelRoot)
            ? Directory.EnumerateFiles(modelRoot, "vocab.json", SearchOption.AllDirectories)
                .FirstOrDefault(file => file.Contains("large-v3", StringComparison.OrdinalIgnoreCase))
            : null;

        if (!File.Exists(path) || !File.Exists(termsPath) || vocabulary is null)
        {
            Console.Error.WriteLine("--check-terms needs a transcript, a list (--terms) and a Whisper model (--models).");
            return 1;
        }

        IReadOnlyList<TranscriptSegment> segments = TranscriptArchive.IsArchive(path)
            ? TranscriptArchive.Load(path).Segments
            : [.. File.ReadAllLines(path).Where(l => l.Length > 0).Select((l, i) => new TranscriptSegment(l, i, i + 1))];
        var terms = TermSpelling.Parse(TermSpelling.Read(termsPath));
        var spelling = new TermSpelling(terms, WhisperTokenizer.LoadFromFile(vocabulary).KnowsWhole);

        var watch = Stopwatch.StartNew();
        var fixes = spelling.FixesFor(segments);
        var first = watch.Elapsed.TotalMilliseconds;

        watch.Restart();
        _ = new WordCorrections().Apply(segments, spelling.FixesFor(segments));
        var again = watch.Elapsed.TotalMilliseconds;

        var words = segments.Sum(s => s.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length);
        Console.WriteLine($"{Path.GetFileName(path)}: {words} words, {terms.Count} terms, "
            + $"{first:F0} ms the first time, {again:F0} ms on each rebuild");

        foreach (var fix in fixes)
        {
            Console.WriteLine($"  {fix.Wrong} -> {fix.Right}   {fix.Score:F2}, "
                + $"{WordCorrections.Occurrences(fix.Wrong, segments)} places");
        }

        return 0;
    }
}
