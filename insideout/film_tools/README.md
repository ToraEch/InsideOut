# Film tool scripts

Copies of the film's lookdev (`nb_lookdev.py`), strand groom (`nb_groom.py`),
prop texture pass (`texture_pass.py`) and image generation service (`nb_gen/`),
scrubbed of story content and otherwise unchanged. InsideOut imports them through
`insideout/wrap/film.py`; to use a live scripts folder instead, set
*Film tools folder* in the add-on preferences.

Keep fixes for InsideOut in the wrapper, so these files can be refreshed from
the originals with a plain copy.
