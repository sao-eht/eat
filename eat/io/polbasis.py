# A uvfits file without POLBASIS and POLMAP has an unknown basis; older mixedpol files used the opposite mapping (XY->LR).
import logging

from astropy.io import fits

POLBASIS_KEY = 'POLBASIS'
POLMAP_KEY = 'POLMAP'
MIXEDPOL = 'MIXEDPOL'
CIRCPOL = 'CIRCPOL'
NO_POLMAP = 'NONE'

def polmap_from_table(table):
    """POLMAP value for a str.maketrans table that relabels X and Y, e.g. 'XY->RL'."""
    return 'XY->' + 'XY'.translate(table)

def read_polbasis(header):
    """Return (polbasis, polmap) from a primary header, or (None, None) if the keywords are absent or invalid."""
    polbasis = header.get(POLBASIS_KEY)
    polmap = header.get(POLMAP_KEY)
    if polbasis is None and polmap is None:
        return None, None
    if polbasis not in (MIXEDPOL, CIRCPOL) or polmap is None or (polbasis == CIRCPOL and polmap != NO_POLMAP):
        logging.warning(f"Ignoring invalid polarization basis keywords {POLBASIS_KEY}={polbasis!r}, {POLMAP_KEY}={polmap!r}")
        return None, None
    return polbasis, polmap

def write_polbasis(header, polbasis, polmap):
    """Write POLBASIS and POLMAP to a primary header. Writes nothing if the basis is unknown (polbasis is None)."""
    if polbasis is None:
        return
    header[POLBASIS_KEY] = (polbasis, 'polarization basis of the visibilities')
    header[POLMAP_KEY] = (polmap, 'mapping of XY feed labels to RL')

def merge_polbasis(bases):
    """
    Combine the (polbasis, polmap) pairs of files being merged into one.

    The result is MIXEDPOL if any input is, otherwise CIRCPOL; (None, None) if any input is unknown.
    Raises ValueError if MIXEDPOL inputs disagree on POLMAP.
    """
    bases = list(bases)
    if any(polbasis is None for polbasis, _ in bases):
        if any(polbasis is not None for polbasis, _ in bases):
            logging.warning(f"Some merged files have no {POLBASIS_KEY}; the merged file will not have one either")
        return None, None

    polmaps = {polmap for polbasis, polmap in bases if polbasis == MIXEDPOL}
    if len(polmaps) > 1:
        raise ValueError(f"Cannot merge files with different {POLMAP_KEY} values: {sorted(polmaps)}")
    if polmaps:
        return MIXEDPOL, polmaps.pop()
    return CIRCPOL, NO_POLMAP

def copy_polbasis(src_fname, dst_fname):
    """
    Copy POLBASIS and POLMAP between uvfits files; useful after ehtim rewrites a file without them.
    Returns True if they were copied, False if the input file does not have them.
    """
    with fits.open(src_fname) as hdulist:
        polbasis, polmap = read_polbasis(hdulist[0].header)
    if polbasis is None:
        return False
    with fits.open(dst_fname, mode='update') as hdulist:
        write_polbasis(hdulist[0].header, polbasis, polmap)
    return True
