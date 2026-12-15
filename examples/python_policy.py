"""A small feedback policy for testing the interface, without a map or camera."""


class Policy:
    def __init__(self):
        # Load your model once here. Keep episode-specific memory in reset().
        self.tried = {}

    def reset(self):
        self.tried.clear()

    def act(self, obs):
        if obs["track"] == "continuous":
            # A constant x command only exercises the continuous action interface.
            return [0.2, 0.0, 0.0]
        # Try a new direction each time we encounter a familiar configuration.
        state = tuple(obs["state"])
        directions = ">UuDd<"
        index = self.tried.get(state, 0)
        if index == len(directions):
            return "stop"
        self.tried[state] = index + 1
        return directions[index]
