# Stage A Leakage Audit Output

Status: mechanical audit completed. This does not rerun VLM continuers.

## Main Findings

- Candidate answer distribution is small and visibly structured; qonly/tiebreak tests remain necessary.
- Path/text leakage scan found 186 files with condition or answer-related terms in path or text.
- SVG scan found 0/41 SVGs with text elements and 41/41 with condition words in SVG source.
- Response audit found 2 qonly files whose response text mentions tie/chance/guess/default/prior.

## Verdict

Existing Stage A positive results should remain exploratory. The audit supports the user's concern: before making a Canvas-specific claim, rerun with nonce filenames, PNG-only inputs, candidate relabeling, salience equalization, and QONLY forced-abstention.

## Files

- `hash_manifest.json`
- `candidate_bias.json`
- `path_and_text_leakage.json`
- `svg_salience_stats.json`
- `response_prior_audit.json`
