# SEDS - ERS External Dataset Audit

## Purpose
Evaluate the ERS Endoscopy Dataset before integration into SEDS.

## Audit Requirements
1. Dataset file inventory
2. Image integrity validation
3. Image dimensions and formats
4. Annotation completeness
5. Class distribution
6. Exact duplicate detection
7. Perceptual duplicate screening
8. Patient/examination grouping
9. Split integrity
10. Label compatibility with SEDS

## Research Safeguards
- Preserve original downloaded files.
- Never modify the existing seds_integrated dataset.
- Distinguish precise and approximate annotations.
- Do not assume image-level independence means patient-level independence.
- Do not merge clinically incompatible labels.
- Document all exclusions and transformations.

## Status
Awaiting ERS dataset access.
