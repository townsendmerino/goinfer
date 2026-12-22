//go:build race

package hybridattn

// raceEnabled lets an exact allocation count opt out: under the race detector sync.Pool drops items at random.
const raceEnabled = true
