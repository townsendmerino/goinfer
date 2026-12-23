package serveapp

import (
	"encoding/json"
	"flag"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// dockerInstr is one Dockerfile instruction, its continuation lines joined.
type dockerInstr struct{ op, args string }

// dockerStages is the Dockerfile's instructions by build stage.
func dockerStages(t *testing.T, path string) [][]dockerInstr {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	for l := range strings.Lines(string(b)) {
		if l = strings.TrimSpace(l); l != "" && !strings.HasPrefix(l, "#") {
			lines = append(lines, l)
		}
	}
	var stages [][]dockerInstr
	for _, l := range strings.Split(strings.ReplaceAll(strings.Join(lines, "\n"), "\\\n", " "), "\n") {
		op, args, _ := strings.Cut(l, " ")
		if op == "FROM" {
			stages = append(stages, nil)
		}
		if len(stages) == 0 {
			t.Fatalf("%q comes before the first FROM", l)
		}
		s := &stages[len(stages)-1]
		*s = append(*s, dockerInstr{op, strings.TrimSpace(args)})
	}
	return stages
}

// instr is the arguments of each op instruction in a stage.
func instr(stage []dockerInstr, op string) []string {
	var out []string
	for _, i := range stage {
		if i.op == op {
			out = append(out, i.args)
		}
	}
	return out
}

// TestDockerfile_matchesTheServer holds the root Dockerfile to what it names outside itself: go.mod's toolchain, the two main
// packages and their version variables, serve's flags, the listener's port and the health route.
func TestDockerfile_matchesTheServer(t *testing.T) {
	root := filepath.Join("..", "..", "..")
	stages := dockerStages(t, filepath.Join(root, "Dockerfile"))
	if len(stages) != 2 {
		t.Fatalf("%d stages, want a build and a runtime one", len(stages))
	}
	build, run := stages[0], stages[1]

	mod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	tc := regexp.MustCompile(`(?m)^toolchain go(\S+)$`).FindSubmatch(mod)
	if tc == nil {
		t.Fatal("go.mod has no toolchain line")
	}
	if from := instr(build, "FROM")[0]; from != "golang:"+string(tc[1])+"-alpine AS build" {
		t.Errorf("the build stage is FROM %s, and go.mod's toolchain is go%s", from, tc[1])
	}
	if env := strings.Join(instr(build, "ENV"), " "); !strings.Contains(env, "CGO_ENABLED=0") || !strings.Contains(env, "GOWORK=off") {
		t.Errorf("the build stage's ENV is %q, want CGO_ENABLED=0 and GOWORK=off", env)
	}
	builds := strings.Join(instr(build, "RUN"), "\n")
	for _, b := range []struct{ pkg, bin, version string }{
		{"./cmd/serve", "goinfer-serve", "internal/app/serveapp"},
		{"./demo/chat", "goinfer-chat", "internal/app/chatapp"},
	} {
		if !strings.Contains(builds, "-o /out/"+b.bin+" "+b.pkg) {
			t.Errorf("the build stage does not build %s as %s", b.pkg, b.bin)
		}
		if !strings.Contains(builds, "goinfer/"+b.version+".injectedVersion=") {
			t.Errorf("%s is built without its version variable", b.bin)
		}
		if !strings.Contains(strings.Join(instr(run, "COPY"), "\n"), "/out/"+b.bin+" ") {
			t.Errorf("the runtime stage does not copy %s", b.bin)
		}
		files, err := filepath.Glob(filepath.Join(root, b.version, "*.go"))
		if err != nil || len(files) == 0 {
			t.Fatalf("%s: %v, %v", b.version, files, err)
		}
		if !slices.ContainsFunc(files, func(f string) bool {
			src, _ := os.ReadFile(f)
			return regexp.MustCompile(`(?m)^(var |\t)injectedVersion\b`).Match(src)
		}) {
			t.Errorf("%s declares no injectedVersion: the Dockerfile's -X sets nothing", b.version)
		}
	}

	var entry []string
	if err := json.Unmarshal([]byte(strings.Join(instr(run, "ENTRYPOINT"), "")), &entry); err != nil || len(entry) < 1 || entry[0] != "goinfer-serve" {
		t.Fatalf("ENTRYPOINT %v (%v), want an exec form running goinfer-serve", entry, err)
	}
	var cmd []string
	if err := json.Unmarshal([]byte(strings.Join(instr(run, "CMD"), "")), &cmd); err != nil || len(cmd) == 0 {
		t.Fatalf("CMD %v (%v), want exec-form default flags so a zero-argument container starts", cmd, err)
	}
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	sf := registerFlags(fs)
	if err := fs.Parse(slices.Concat(entry[1:], cmd)); err != nil {
		t.Fatalf("serve does not take ENTRYPOINT and CMD's flags: %v", err)
	}
	if len(sf.cfg.models) == 0 && sf.cfg.embedPath == "" && !sf.cfg.allowAdmin && !sf.cfg.web && sf.cfg.adminSocket == "" {
		t.Error("ENTRYPOINT with default CMD gives none of -model, -embed-model, -web, -allow-admin or -admin-socket")
	}
	host, port, err := net.SplitHostPort(*sf.addr)
	if err != nil || host != "0.0.0.0" {
		t.Errorf("the ENTRYPOINT listens on %s, want every interface of the container", *sf.addr)
	}
	if got := instr(run, "EXPOSE"); !slices.Equal(got, []string{port}) {
		t.Errorf("EXPOSE %v, and the server listens on %s", got, port)
	}

	main, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatal(err)
	}
	health := strings.Join(instr(run, "HEALTHCHECK"), "")
	if !strings.Contains(health, "http://127.0.0.1:"+port+"/health") || !strings.Contains(string(main), `"GET /health"`) {
		t.Errorf("HEALTHCHECK %q does not ask the server's GET /health on port %s", health, port)
	}
	if !strings.Contains(health, `"Authorization: Bearer $GOINFER_API_KEY"`) {
		t.Error("the HEALTHCHECK sends no key, and /health answers 401 without it")
	}

	users := instr(run, "USER")
	if len(users) == 0 || users[len(users)-1] == "root" || strings.HasPrefix(users[len(users)-1], "0") {
		t.Errorf("USER %v: the server runs as root", users)
	}
	if vol := instr(run, "VOLUME"); !slices.Equal(vol, []string{"/models"}) || !slices.Contains(instr(run, "ENV"), "XDG_CACHE_HOME=/models") {
		t.Errorf("VOLUME %v, want /models, the directory XDG_CACHE_HOME puts pulled models under", vol)
	}
	if !strings.Contains(strings.Join(instr(run, "RUN"), "\n"), "ca-certificates") {
		t.Error("the runtime stage installs no CA certificates: an hf: reference cannot be fetched")
	}
}

// TestDockerignore_keepsWhatTheBinariesNeed: no file the Dockerfile's two binaries compile or embed is left out of the build
// context, for either architecture the base images are used on.
func TestDockerignore_keepsWhatTheBinariesNeed(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(root, ".dockerignore"))
	if err != nil {
		t.Fatal(err)
	}
	var ignore []string
	for l := range strings.Lines(string(b)) {
		if l = strings.TrimSpace(l); l != "" && !strings.HasPrefix(l, "#") {
			if strings.HasPrefix(l, "!") {
				t.Fatalf("%s: this test reads no exceptions; teach ignoredBy them first", l)
			}
			ignore = append(ignore, l)
		}
	}
	if ignoredBy(ignore, "testdata/x/model.gguf") == "" || ignoredBy(ignore, "a/b/model.gguf") == "" || ignoredBy(ignore, "cmd/serve/main.go") != "" {
		t.Fatal("ignoredBy does not read the file's patterns")
	}

	seen := 0
	for _, arch := range []string{"amd64", "arm64"} {
		cmd := exec.Command("go", "list", "-deps", "-json=Dir,Module,GoFiles,SFiles,HFiles,EmbedFiles", "./cmd/serve", "./demo/chat")
		cmd.Dir = root
		cmd.Env = append(os.Environ(), "GOWORK=off", "CGO_ENABLED=0", "GOOS=linux", "GOARCH="+arch)
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("go list: %v", err)
		}
		dec := json.NewDecoder(strings.NewReader(string(out)))
		for dec.More() {
			var p struct {
				Dir                                 string
				Module                              *struct{ Main bool }
				GoFiles, SFiles, HFiles, EmbedFiles []string
			}
			if err := dec.Decode(&p); err != nil {
				t.Fatal(err)
			}
			if p.Module == nil || !p.Module.Main {
				continue
			}
			dir, err := filepath.Rel(root, p.Dir)
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range slices.Concat(p.GoFiles, p.SFiles, p.HFiles, p.EmbedFiles) {
				seen++
				if f = filepath.ToSlash(filepath.Join(dir, f)); ignoredBy(ignore, f) != "" {
					t.Errorf("%s is built into the image's binaries, and .dockerignore's %s leaves it out", f, ignoredBy(ignore, f))
				}
			}
		}
	}
	if seen < 100 {
		t.Errorf("go list named %d files: the check saw almost nothing", seen)
	}
}

// ignoredBy is the first .dockerignore pattern that leaves the slash-separated path out of the context, or "". It reads a
// path from the root, which takes everything below it, and **/*suffix.
func ignoredBy(patterns []string, path string) string {
	for _, p := range patterns {
		if suffix, ok := strings.CutPrefix(p, "**/*"); ok {
			if strings.HasSuffix(path, suffix) {
				return p
			}
		} else if path == p || strings.HasPrefix(path, p+"/") {
			return p
		}
	}
	return ""
}
