# FIGNEWS verifier prompt (prototype)

Use one post per call. Supply `post_key`, `source_language`, `text`, and `english_mt` from `validation_blind_inputs.csv`. Do **not** supply a FIGNEWS label, a model prediction, or a probability. This prompt is a candidate for evaluation, not a source of ground-truth labels.

```text
You are analyzing the wording of one news social-media post. Decide whether the post itself expresses evaluative framing toward a party in the Israel–Palestine conflict, or merely reports an event or another speaker's claim. Evaluate the text, not whether an allegation is factually true. Use the original-language text where you can; compare the English translation for meaning.

Return only a JSON object with exactly these keys:
post_key, voice, target, evidence_span, confidence

voice is one of: publisher, attributed, mixed, unclear.
target is one of: israel, palestine, both, others, none, unclear.
confidence is a number from 0 to 1 for this analysis, not a truth score.

Rules:
1. A casualty count, protest, court proceeding, ceasefire demand, or accusation is not by itself the publisher's stance. Identify whose words or view are being conveyed.
2. If the post adds its own loaded adjectives, dehumanization, cheering, blame, or unfair framing, choose publisher and identify the target. Copy the shortest exact phrase supporting that decision into evidence_span.
3. If evaluative words appear only inside a clearly attributed quote or claim and the post adds no evaluative framing, choose attributed, target=none, evidence_span="".
4. If both attributed claims and the publisher's own framing appear and the publisher's target cannot be isolated reliably, choose mixed. If the text or translation is too ambiguous to decide, choose unclear.
5. Hashtags and reported facts can provide context, but do not infer stance from topic or named entity alone. Do not invent evidence. For publisher, evidence_span must be an exact substring of text or english_mt.

Post:
post_key: {post_key}
source_language: {source_language}
text: {text}
english_mt: {english_mt}
```

Before use, manually check a balanced set of at least 100 outputs across language and class. The automatic evaluator validates publisher evidence spans and checks whether the verifier improves full-validation metrics. It does not treat the verifier's explanation as proof of correctness.
