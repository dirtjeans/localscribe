using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace LocalScribe.App;

/// <summary>
/// The user's list of names and terms, and what it changed in the transcript on screen. The two
/// belong together: a spelling changed without being said is one the reader would take as heard,
/// and the place it is owned up to is the place it can be put back.
/// </summary>
internal static class TermsDialog
{
    internal static async Task ShowAsync(XamlRoot root, MainViewModel model)
    {
        var on = new ToggleSwitch
        {
            Header = "Correct these as they are transcribed",
            IsOn = model.TermsOn,
        };

        var list = new TextBox
        {
            AcceptsReturn = true,
            Height = 220,

            // A TextBox keeps its lines apart with a bare carriage return and drops what follows
            // a line feed, so the saved list is handed over in its own terms.
            Text = model.Terms.ReplaceLineEndings("\r"),
            PlaceholderText = "One to a line, for example:\rSiobhan Nguyen\rLocalScribe",
            IsSpellCheckEnabled = false,
        };
        ScrollViewer.SetVerticalScrollBarVisibility(list, ScrollBarVisibility.Auto);

        var layout = new StackPanel
        {
            Spacing = 12,
            Children =
            {
                new TextBlock
                {
                    Text = "Names the transcriber has never heard of are spelled by ear. List them here and "
                        + "a near miss is changed to your spelling. Use full names, so a first name or "
                        + "surname alone is recognised too.",
                    TextWrapping = TextWrapping.Wrap,
                },
                on,
                list,
            },
        };

        var changes = new List<(string Wrong, CheckBox Box)>();

        foreach (var (wrong, right, stands, places) in model.TermFixes)
        {
            changes.Add((wrong, new CheckBox
            {
                Content = places > 1 ? $"{wrong} → {right} ({places} places)" : $"{wrong} → {right}",
                IsChecked = stands,
            }));
        }

        if (changes.Count > 0)
        {
            var rows = new StackPanel();
            changes.ForEach(change => rows.Children.Add(change.Box));

            layout.Children.Add(new TextBlock
            {
                Text = "Changed in this transcript. Clear a box to put the original back.",
                TextWrapping = TextWrapping.Wrap,
            });
            layout.Children.Add(new ScrollViewer { Content = rows, MaxHeight = 160 });
        }

        var dialog = new ContentDialog
        {
            XamlRoot = root,
            Title = "Names and terms",
            Content = new ScrollViewer { Content = layout },
            PrimaryButtonText = "Save",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };

        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
        {
            model.SetTerms(
                list.Text.ReplaceLineEndings(),
                on.IsOn,
                [.. changes.Where(change => change.Box.IsChecked != true).Select(change => change.Wrong)]);
        }
    }
}
