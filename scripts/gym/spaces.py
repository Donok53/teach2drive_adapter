"""Small metadata-only subset of gym.spaces used by ChauffeurNet ObsManager."""


class Box:
    def __init__(self, low, high, shape=None, dtype=None):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype


class Dict:
    def __init__(self, spaces):
        self.spaces = spaces

    def __getitem__(self, key):
        return self.spaces[key]
