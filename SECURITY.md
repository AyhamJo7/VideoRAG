# Security Policy

## Supported Versions

Only the latest commit on the default branch receives security fixes.

## Reporting a Vulnerability

Please report vulnerabilities privately through GitHub:
**Security tab, then "Report a vulnerability"** on this repository
(https://github.com/AyhamJo7/VideoRAG/security/advisories/new).

**Please do not open a public issue or pull request that describes the vulnerability.**
If private reporting is unavailable, open an issue that only asks for a private contact channel and
contains no technical details.

Please include:

* A description of the vulnerability and its impact
* Steps to reproduce, or a proof of concept
* The affected commit or version
* A suggested fix, if you have one

You can expect an acknowledgement within a few days. If the issue is confirmed, a fix is released
and the report is credited unless you prefer to stay anonymous.

## Scope

Vulnerabilities in the ingestion pipeline (video and transcript handling), the Streamlit
app, the Milvus client and the answer generator are in scope. Examples: unsafe handling of
untrusted video files or paths, prompt-injection paths that expose secrets, and leaked
API keys.

## Security Best Practices

When using VideoRAG:

* Only process videos you have the rights to, and treat video files from others as untrusted input
* Keep `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` in environment variables, never in the repository
* Do not expose the Milvus port or the Streamlit app to the public internet without authentication
