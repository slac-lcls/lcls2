# KvikIO fix plan review response

Independent plan verdict: **pass**, no blocking findings, against current code
`220dcd0704727fc370eddc3053f2ad995d308d96` and the plan hash recorded in status.
The reviewed proposal is unchanged. The following accepted review suggestions
are implementation checklist clarifications; no dependency or production code
has been changed and no new runtime result is claimed.

| Finding | Disposition | Implementation checklist |
| --- | --- | --- |
| KIO-PLAN-01 | Accepted for implementation | Explicitly audit null/current-stream touchpoints in gpu_input.py, context.py, gpu_detector.py and gpu_allocation.py; classify each as completion registered on a lease, host joined, or requiring an explicit dependency. Add a device case with an on_gpu_view consumer on the default stream followed immediately by attempted reuse of that slot for a fallback read. Verify the old consumer's result and the new input bytes, and establish that the lease completion fence orders reuse under both copy-stream flags. |
| KIO-PLAN-02 | Accepted for implementation | Add nonblocking background-event/Stream.null.done queries immediately before ds/issue and after ds/wait, associated with the background generation and refill. Require background still pending at issue for every refill counted toward the comparison. Preserve actual API/copy/background GPU correlation as the primary evidence; a query alone does not prove overlap. |

Using a borrowed GPU view after its context has exited is unsupported and was
never made safe by incidental default-stream ordering. The test uses registered
consumers within the supported lifetime contract, not escaped aliases.

If scheduling on SDF lets the background complete before a tested read, label
that case inconclusive and adjust the controlled reproduction before counting it;
do not treat a short worker wait alone as a pass. No performance timing threshold
is added to pytest.

Reviewer limitations, including lack of independent execution and lack of direct
external KvikIO-source access, remain in kvikio-fix-plan-review-01.json.
