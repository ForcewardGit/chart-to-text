# Build Chart to Text

Build a working prototype that turns a chart screenshot into a short, accessible
description and a readable data table. The user should be able to understand
the main point of the chart and tell which values the tool could read.

Start with a runnable Python notebook for Colab. Make it easy for a student to
run from top to bottom. Show the input chart, the summary, and the extracted
table together in the notebook.

## 1. Scope the first version

- Input: one PNG or JPEG containing one chart.
- Let the user select **Bar/column** or **Line**. Start with one series per chart.
- Support horizontal bars, vertical columns, and straightforward line charts.
- If the chart is too blurry, cropped, or outside this scope, return a clear
  message and explain which detail prevented a reliable reading.

## 2. Generate examples before loading the model

Use Python and Matplotlib to generate fictional charts and keep the original
values as the expected answers. Include at least these four cases:

1. A labeled column chart: Jan = 120, Feb = 150, Mar = 130 orders.
2. The same chart without printed values.
3. The same chart with one numeric label obscured.
4. A labeled line chart with a clear rise and fall.

Add a labeled horizontal bar chart to verify that both orientations work.
Keep at least one chart out of the prompt examples so it can be used to test
the pipeline.

## 3. Read the chart with a vision-language model

- If `workshop3_pt2.ipynb` is attached, inspect its Qwen vision-language
  section and reuse its image-to-model workflow where practical.
- Try `Qwen/Qwen3-VL-2B-Instruct` first. Use a single configurable model ID so
  the workshop's 8B model can be tried later with the same inputs.
- Keep package installation, model loading, and chart analysis in separate
  notebook cells. Load the model once and reuse it across charts.
- Ask the model for structured JSON with:
  - `title`, `chart_type`, `x_axis`, `y_axis`, `unit`, and `series_name`
  - `rows`, each with `label`, `value`, and `value_status`
  - `visual_observations` for visible qualitative patterns
  - `warnings` for ambiguous labels, axes, units, or chart layout
- Use `value_status = "printed"` for a directly readable numeric label and
  `"unreadable"` or `"not_printed"` otherwise. Use JSON `null` for values in
  the last two cases. Preserve displayed units, signs, percentages, and
  scale markers. Treat a printed rounded value as the displayed value.
- Validate the JSON before displaying it. On invalid output, retry once with
  a shorter format reminder, then show that extraction failed.

## 4. Produce the description and table

- Show a short description of what the chart measures, followed by one or
  two takeaway sentences and a table with Category/Date, Series, Value,
  and Readability.
- Use Python for arithmetic and numeric comparisons. If a value is missing,
  qualify any ranking as being among the readable values.
- Keep qualitative observations separate from exact values. For example,
  “February appears to have the tallest bar” is allowed when visually clear.
  An unlabeled bar should still have a blank numeric cell.
- Display the table as selectable text with readable headers. Include a CSV
  download or export cell if it takes little additional work.

## 5. Verify the prototype

Run the fictional examples and report the actual results:

- **Labeled chart:** measure how many category–value pairs match the source.
- **Unlabeled chart:** check that every exact numeric cell stays blank.
- **Obscured label:** check that the hidden value stays unknown and other
  readable values are preserved.
- **Line chart:** check that dates stay in order and the takeaway matches
  the visible pattern.
- **Horizontal chart:** verify that values attach to the right category.

Test JSON validation and table rendering independently with a clearly labeled
fixture. If model inference is blocked, state the blocker and which checks
ran. Report fixture results separately from live model results.

## 6. Deliver

Deliver the runnable notebook with brief setup instructions, generated sample
charts, and a compact table of test results. Use fictional data for the
public demo. Add a short note explaining how to test a sanitized Power BI
screenshot against that visual's exported values.

Build and test the notebook before adding a web interface or more chart types.
A successful first demo is: **a screenshot goes in, an accurate description
and readable table come out, and unavailable values stay blank.**