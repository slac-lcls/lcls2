# Response to migration review 1

Reviewed commit 59d14e684a75a5bb64bb8e87cabbb20d43cfa1ce passed with three non-blocking findings. All are accepted and fixed:

- TM-R1-01: the regression README now describes implemented Perlmutter/SDF dispatch while retaining pending native-workload and remaining SDF hardware qualification. Placement wording covers the selected site. This is a deliberate documentation correction, with no runtime code change.
- TM-R1-02: migration instructions distinguish the documented Python 3.9+ target from validation performed only on Python 3.11.
- TM-R1-03: the source inventory now records imported SHA256s and modified_after_extraction for each source file. The two obsolete manifest/FORMAT links are marked replaced, not redirected.

Validation: 77 local links resolve; all imported source hashes recomputed; all 26 Python files and default profile remain byte-identical. No runtime/test code changed, so the passing 145-test result is retained without a redundant rerun. The migration remains pending human review; results-branch interim use and no branch retirement are unchanged.
