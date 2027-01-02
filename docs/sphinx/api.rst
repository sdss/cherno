
.. _api:

cherno Reference
================

.. _api-astrometry:

Astrometry
----------

.. automodule:: cherno.astrometry
   :members:
   :undoc-members:
   :show-inheritance:

.. _api-proc-images:

Processed images
----------------

For each GFA image the guider writes a ``proc-`` file with the astrometric solution, the results of the fit, and the calibrations used in the header of the first extension, and tables with the detections (``CENTROIDS``), the coordinates of the GFAs (``GFACOORD``), and the Gaia matches (``GAIAMATCH``). The calibrated image is not included, but can be recreated if the raw image and the calibrations are available.

.. code-block:: python

    from cherno.guider import get_proc_data

    data = get_proc_data("/data/gcam/61403/proc-gimg-gfa3n-0100.fits")

.. autofunction:: cherno.guider.get_proc_data
