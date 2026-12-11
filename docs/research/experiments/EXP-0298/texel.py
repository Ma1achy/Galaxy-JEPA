"""Map the same physical projected ray to a new array-centre convention."""

def scale_texel_coordinate(reference, factor):
    return factor*(reference+0.5)-0.5
