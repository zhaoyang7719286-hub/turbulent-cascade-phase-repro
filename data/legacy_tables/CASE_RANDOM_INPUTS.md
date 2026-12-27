# Manuscript case labels and random-number inputs
The paper uses start numbers rather than raw RNG seed values.

| Start | Preparation seed for L, V, R and H | Phase-mask seed for L, V, R and H | Additional L start (L+) preparation seed | L+ phase-mask seed |
| --- | ---: | ---: | ---: | ---: |
| 1 | 410001 | 510001 | 410006 | 510006 |
| 2 | 410002 | 510002 | 410007 | 510007 |
| 3 | 410003 | 510003 | 410008 | 510008 |
| 4 | 410004 | 510004 | 410009 | 510009 |
| 5 | 410005 | 510005 | 410010 | 510010 |

P continues H start 4. L+ start 2 is the reversed-order case at both reported filter widths.
In the nine checkpoint-by-mask runs, masks 1–3 use seeds 2026074101–2026074103, respectively.
The archived dose calculation uses seed `820001 + 10*i + b` for band `b`;
the matched calculation uses `610001 + 10*i + r` for `r=0,1,2`.
Here `i` is the zero-based start index in the corresponding script.
