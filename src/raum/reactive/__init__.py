"""Reactive local safety on a per-frame MoGe-2 stream.

``contract`` holds the
data contracts (offer, commit and plan references, the frame ring, the decision pin, the
verdict slot and ``validate_reactive_frame``). Submodules are imported explicitly; importing
this package has no side effects and loads no torch, platform or shared-memory state.
"""
