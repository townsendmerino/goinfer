package adminsock

import (
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// shortSockDir is a private directory with a path short enough for a Unix socket (108 bytes on Linux).
func shortSockDir(t *testing.T) string {
	t.Helper()
	tmpRoot := ""
	if runtime.GOOS == "darwin" {
		tmpRoot = "/tmp"
	}
	base, err := os.MkdirTemp(tmpRoot, "gi-as-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(base) })
	if err := os.Chmod(base, 0o700); err != nil {
		t.Fatal(err)
	}
	return base
}

// TestStart_refusesAFileThatIsNotASocket: -admin-socket pointed at an existing regular file refuses to start and
// leaves the file as it was, rather than deleting it to make room.
func TestStart_refusesAFileThatIsNotASocket(t *testing.T) {
	path := filepath.Join(shortSockDir(t), "notes.txt")
	if err := os.WriteFile(path, []byte("keep me"), 0o600); err != nil {
		t.Fatal(err)
	}
	closeFn, err := Start(http.NewServeMux(), path)
	if err == nil {
		closeFn()
		t.Fatal("Start replaced a regular file at the socket path")
	}
	if !strings.Contains(err.Error(), "not a socket") {
		t.Errorf("err = %v; want it to say the path is not a socket", err)
	}
	if b, rerr := os.ReadFile(path); rerr != nil || string(b) != "keep me" {
		t.Fatalf("the file at the path after the refusal: %q, %v", b, rerr)
	}
}

// TestStart_refusesALiveSocket: a second server given the path of one still answering refuses to start, and the first
// keeps its socket.
func TestStart_refusesALiveSocket(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("AF_UNIX socket files are not told apart from other files there")
	}
	path := filepath.Join(shortSockDir(t), "a.sock")
	closeFirst, err := Start(http.NewServeMux(), path)
	if err != nil {
		t.Fatal(err)
	}
	defer closeFirst()
	closeSecond, err := Start(http.NewServeMux(), path)
	if err == nil {
		closeSecond()
		t.Fatal("a second Start took over a socket another server answers on")
	}
	if !strings.Contains(err.Error(), "answering") {
		t.Errorf("err = %v; want it to say another server is answering", err)
	}
	c, err := net.Dial("unix", path)
	if err != nil {
		t.Fatalf("the first server's socket no longer answers after the refused Start: %v", err)
	}
	_ = c.Close()
}

// TestStart_replacesAStaleSocket: a socket file left by a server that died (nothing answers on it) is replaced.
func TestStart_replacesAStaleSocket(t *testing.T) {
	path := filepath.Join(shortSockDir(t), "a.sock")
	ln, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	ln.(*net.UnixListener).SetUnlinkOnClose(false)
	_ = ln.Close() // the file stays, as after a crash
	if _, err := os.Lstat(path); err != nil {
		t.Fatalf("no stale socket file to test with: %v", err)
	}
	closeFn, err := Start(http.NewServeMux(), path)
	if err != nil {
		t.Fatalf("Start over a stale socket: %v", err)
	}
	defer closeFn()
	c, err := net.Dial("unix", path)
	if err != nil {
		t.Fatalf("the new socket does not answer: %v", err)
	}
	_ = c.Close()
}
