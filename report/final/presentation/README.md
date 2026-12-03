# Editable presentation source

**Superseded for the five-minute video:** use the [December2 whole-project discussion brief](../meeting-brief/README.md). These older slides/outline are retained as historical source and are not the current recording plan.

`build.mjs` builds the 10-slide working presentation from editable text, shapes and tables. The default output is `gs-fuse-working-v6.pptx` in this directory; an optional first argument selects a different output path. The script also renders slide previews into a newly created operating-system temporary directory and prints its path. The generated PPTX is a working draft, and its research claims and source notes should be checked against the linked aggregate evidence before presentation.

The build requires Node.js, the first-party `@oai/artifact-tool` package available to Node's module resolver, and the first-party `artifact_tool_utils.mjs` presentation helper from the corresponding presentation runtime. Set `GSF_PRESENTATION_HELPER` to the absolute path of that helper in the local runtime; it is deliberately not tied to any account or machine. For example, after configuring the runtime and package resolution:

```sh
GSF_PRESENTATION_HELPER=/path/to/artifact_tool_utils.mjs node report/final/presentation/build.mjs /path/to/output.pptx
```

The builder uses the repository location derived from its own file path, not the current working directory. Generated previews are temporary and are not required source files. Validate the resulting PPTX and inspect all changed slides before distribution; successful generation alone is not a visual or scientific verification.
