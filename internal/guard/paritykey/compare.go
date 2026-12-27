package paritykey

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
)

// Side is one end of a push, as Compare needs it: each family's two keys, dependency files and program list, each listed
// fixture's fingerprints, the content digest of every dependency path, and today's tail.
type Side struct {
	Definition    string // TodayDefinition
	Tail          string
	Today         map[string]string
	Shadow        map[string]string
	Files         map[string][]string
	Programs      map[string][]string
	Fixture       map[string]string            // fixture directory -> its entries in the program table, every GOARCH
	Loaders       map[string][]string          // family -> its loader fixtures (LoaderRule); empty when it keeps the loader files
	Dropped       map[string][]string          // family -> the loader files its loader fixtures stand for
	LoaderFixture map[string]string            // loader fixture -> its entries in the loader table, every GOARCH and mode
	LoaderEntries map[string]map[string]string // loader fixture -> "GOARCH mode" -> its digest in the loader table
	Content       map[string]string
}

// LoadSide reads a Side from src.
func LoadSide(src Source) (Side, error) {
	m, err := ReadManifest(src)
	if err != nil {
		return Side{}, err
	}
	tail, err := TodayTail(src)
	if err != nil {
		return Side{}, err
	}
	def, err := TodayDefinition(src)
	if err != nil {
		return Side{}, err
	}
	progs, err := ReadProgramTable(src)
	if err != nil {
		return Side{}, err
	}
	loaders, err := ReadLoaderTable(src)
	if err != nil {
		return Side{}, err
	}
	s := Side{Definition: def, Tail: tail, Today: map[string]string{}, Shadow: map[string]string{}, Files: map[string][]string{},
		Programs: map[string][]string{}, Fixture: map[string]string{}, Content: map[string]string{},
		Loaders: map[string][]string{}, Dropped: map[string][]string{}, LoaderFixture: map[string]string{},
		LoaderEntries: map[string]map[string]string{}}
	for name, fam := range m.Families {
		if s.Today[name], err = TodayKeyWithLoaders(src, m, fam, def, tail, progs, loaders); err != nil {
			return Side{}, fmt.Errorf("%s: %w", name, err)
		}
		if s.Shadow[name], err = ShadowKey(src, m, fam, tail, progs, loaders); err != nil {
			return Side{}, fmt.Errorf("%s: %w", name, err)
		}
		s.Files[name] = DepFiles(m, fam)
		s.Loaders[name], s.Dropped[name] = LoaderRule(fam, loaders)
		for _, f := range s.Loaders[name] {
			if s.LoaderFixture[f], err = LoaderDigest([]string{f}, loaders); err != nil {
				return Side{}, fmt.Errorf("%s: %w", name, err)
			}
			s.LoaderEntries[f] = map[string]string{}
			for arch, fxs := range loaders {
				for mode, d := range fxs[f] {
					s.LoaderEntries[f][arch+" "+mode] = d
				}
			}
		}
		s.Programs[name] = slices.Clone(fam.Programs)
		slices.Sort(s.Programs[name])
		for _, f := range fam.Programs {
			if s.Fixture[f], err = ProgramsDigest([]string{f}, progs); err != nil {
				return Side{}, fmt.Errorf("%s: %w", name, err)
			}
		}
		for _, p := range s.Files[name] {
			if _, ok := s.Content[p]; !ok {
				if s.Content[p], err = ContentDigest(src, p); err != nil {
					return Side{}, err
				}
			}
		}
	}
	return s, nil
}

// Class is how today's key and the shadow key judged one family across a push.
type Class string

const (
	AgreeStale Class = "agree-stale"
	AgreeFresh Class = "agree-fresh"
	OldOnly    Class = "old-only" // today's key re-stales, the shadow key does not
	NewOnly    Class = "new-only" // the shadow key re-stales, today's key does not
	Added      Class = "added"
	Removed    Class = "removed"
)

// Verdict is one family's class, the inputs of its keys that moved, and whether a disagreement is explained.
type Verdict struct {
	Family    string   `json:"family"`
	Class     Class    `json:"class"`
	Moved     []string `json:"moved,omitempty"`
	Explained bool     `json:"explained"`
	Reason    string   `json:"reason,omitempty"`
}

// Compare classes every family across a push from before to after. An old-only verdict is explained when every moved
// input is the key's definition (today's key took the builders out), a builder file of a family with programs on a push
// with a side keyed by DefinitionFiles (BuilderFile; under the builder rule neither key reads one), or a loader file this family's loader digest stands for (Dropped); a
// change on a path no fixture exercises reads the same, so a grade reads those pushes' diffs. A new-only verdict is explained when the only moved inputs are the family's program and loader lists, or loader identities whose
// fixtures only gained table entries (loaderEntriesOnlyGrew), and no loader fixture left its list while its program stayed (loaderListShrank). Every other disagreement is unexplained.
func Compare(before, after Side) []Verdict {
	var out []Verdict
	for name, ak := range after.Today {
		v := Verdict{Family: name, Explained: true}
		bk, ok := before.Today[name]
		if !ok {
			v.Class = Added
			out = append(out, v)
			continue
		}
		v.Moved = moved(before, after, name)
		oldStale, newStale := bk != ak, before.Shadow[name] != after.Shadow[name]
		switch {
		case oldStale && newStale:
			v.Class = AgreeStale
		case !oldStale && !newStale:
			v.Class = AgreeFresh
		case oldStale:
			v.Class = OldOnly
			// A builder explains today's key moving alone only where today's key reads the builders and the shadow key does not:
			// a family with programs, on a side keyed by DefinitionFiles. Under the builder rule neither key reads them.
			// Under the builder rule on both sides, a family with programs has its builders in neither key: one that moved neither
			// explains nor refutes the verdict, and something else must explain it.
			hasPrograms := len(after.Programs[name]) > 0
			hasLoaders := len(after.Loaders[name]) > 0
			builderRule := (before.Definition == DefinitionPrograms || before.Definition == DefinitionLoaders) &&
				(after.Definition == DefinitionPrograms || after.Definition == DefinitionLoaders)
			loaderRule := before.Definition == DefinitionLoaders && after.Definition == DefinitionLoaders
			builders := hasPrograms && !builderRule
			loadersExplain := hasLoaders && !loaderRule
			defChanged, others := false, []string(nil)
			v.Explained = true
			for _, m := range v.Moved {
				switch {
				case m == "key definition":
					defChanged = true
				case hasPrograms && builderRule && BuilderFile(m):
				case hasLoaders && loaderRule && slices.Contains(after.Dropped[name], m):
				case (builders && BuilderFile(m)) || (loadersExplain && slices.Contains(after.Dropped[name], m)):
					others = append(others, m)
				default:
					v.Explained = false
				}
			}
			v.Explained = v.Explained && (defChanged || len(others) > 0)
			switch {
			case !v.Explained:
				v.Reason = "today's key moved on an input the shadow key also reads"
			case defChanged && len(others) == 0:
				v.Reason = "the key's definition changed (" + before.Definition + " -> " + after.Definition + "); no input it reads moved"
			case defChanged:
				v.Reason = "the key's definition changed (" + before.Definition + " -> " + after.Definition + "), and the other inputs that moved (" +
					strings.Join(others, ", ") + ") are builder or loader files the shadow key does not read"
			default:
				v.Reason = "only builder or loader files moved, and no program or loader identity of the family did: a refactor, or a change on a path no fixture exercises"
			}
		default:
			v.Class = NewOnly
			v.Explained = len(v.Moved) > 0
			grew := false
			for _, m := range v.Moved {
				switch {
				case m == "program list" || m == "loader list":
				case m == "loaders" && loaderEntriesOnlyGrew(before, after, name):
					grew = true
				default:
					v.Explained = false
				}
			}
			switch {
			case v.Explained && grew && !loaderListShrank(before, after, name):
				v.Reason = "a loader fixture's table entries grew and none it held moved: the loader table now covers more, no identity changed"
			case v.Explained && loaderListShrank(before, after, name):
				v.Explained = false
				v.Reason = "a loader fixture left the family's list while its program list kept it: an edit to the loader table, not to a dependency"
			case v.Explained:
				v.Reason = "the family's program or loader list changed"
			default:
				v.Reason = "the shadow key moved while today's did not: a program or a loader identity moved from a file outside the family's dependencies"
			}
		}
		out = append(out, v)
	}
	for name := range before.Today {
		if _, ok := after.Today[name]; !ok {
			out = append(out, Verdict{Family: name, Class: Removed, Explained: true})
		}
	}
	slices.SortFunc(out, func(a, b Verdict) int { return cmp.Compare(a.Family, b.Family) })
	return out
}

// loaderEntriesOnlyGrew reports whether every loader fixture listed on both sides whose entries differ only gained entries:
// each entry it held before is present after with the same digest. A new entry (a GGUF fixture's parsed config, say) moves
// the loader digest without any identity it already stood for moving.
func loaderEntriesOnlyGrew(before, after Side, name string) bool {
	for _, f := range after.Loaders[name] {
		if !slices.Contains(before.Loaders[name], f) || before.LoaderFixture[f] == after.LoaderFixture[f] {
			continue
		}
		b, a := before.LoaderEntries[f], after.LoaderEntries[f]
		if len(b) == 0 || len(a) <= len(b) {
			return false
		}
		for k, d := range b {
			if a[k] != d {
				return false
			}
		}
	}
	return true
}

// loaderListShrank reports whether a fixture left the family's loader list though its program fixture is still in the program list. The list
// is derived from the loader table, so only the table's edit does that, and it can hide an identity change: the fixture stops being compared.
func loaderListShrank(before, after Side, name string) bool {
	for _, f := range before.Loaders[name] {
		if slices.Contains(after.Loaders[name], f) {
			continue
		}
		if slices.Contains(after.Programs[name], strings.TrimSuffix(f, ".gguf")) {
			return true
		}
	}
	return false
}

// moved names the inputs of a family's keys that differ between the sides: the key's definition, the file list, a
// dependency path, today's tail, the program and loader lists, and the fingerprints or loader identity of a fixture listed on both sides.
func moved(before, after Side, name string) []string {
	var out []string
	if before.Definition != after.Definition {
		affectsPrograms := before.Definition == DefinitionFiles || after.Definition == DefinitionFiles
		if (affectsPrograms && (len(before.Programs[name]) > 0 || len(after.Programs[name]) > 0)) ||
			(!affectsPrograms && (len(before.Loaders[name]) > 0 || len(after.Loaders[name]) > 0)) {
			out = append(out, "key definition")
		}
	}
	if strings.Join(before.Files[name], "\x00") != strings.Join(after.Files[name], "\x00") {
		out = append(out, "file list")
	}
	for _, p := range after.Files[name] {
		if b, ok := before.Content[p]; ok && b != after.Content[p] {
			out = append(out, p)
		}
	}
	if before.Tail != after.Tail {
		out = append(out, "today's tail")
	}
	if strings.Join(before.Programs[name], "\x00") != strings.Join(after.Programs[name], "\x00") {
		out = append(out, "program list")
	}
	// A fixture on both sides whose fingerprints moved, whether or not the list also changed.
	for _, f := range after.Programs[name] {
		if b, ok := before.Fixture[f]; ok && slices.Contains(before.Programs[name], f) && b != after.Fixture[f] {
			out = append(out, "programs")
			break
		}
	}
	if strings.Join(before.Loaders[name], "\x00") != strings.Join(after.Loaders[name], "\x00") {
		out = append(out, "loader list")
	}
	for _, f := range after.Loaders[name] {
		if b, ok := before.LoaderFixture[f]; ok && slices.Contains(before.Loaders[name], f) && b != after.LoaderFixture[f] {
			out = append(out, "loaders")
			break
		}
	}
	return out
}
