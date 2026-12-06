package adminsock

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"syscall"
	"time"
)

// DefaultSocketPath returns the suggested -admin-socket path for help text and
// the admin CLI's default when -admin-socket is omitted on the subcommand line.
func DefaultSocketPath() string {
	if runtime.GOOS == "darwin" {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, "Library", "Application Support", "goinfer", "admin.sock")
		}
	}
	return "/run/goinfer/admin.sock"
}

// DirSafe refuses a directory writable by group or others unless sticky (/tmp),
// preventing another local user from swapping the unauthenticated socket file.
func DirSafe(dir string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	fi, err := os.Stat(dir)
	if err != nil {
		return fmt.Errorf("admin socket directory: %w", err)
	}
	if perm := fi.Mode().Perm(); perm&0o022 != 0 && fi.Mode()&os.ModeSticky == 0 {
		return fmt.Errorf("admin socket directory %s is writable by its group or by everyone (mode %04o): the socket has no key, its file permissions are the lock, and anyone who can write the directory can swap the file; put it in a directory only you can write (chmod 700, or the default path)", dir, perm)
	}
	return nil
}

// Listen binds a Unix socket at path with mode 0600 from the instant it is
// reachable by staging inside a 0700 directory beside path and renaming into place.
func Listen(path string) (net.Listener, error) {
	if runtime.GOOS == "windows" {
		ln, err := net.Listen("unix", path)
		if err != nil {
			return nil, fmt.Errorf("listen: %w", err)
		}
		ln.(*net.UnixListener).SetUnlinkOnClose(false) // Start's close function decides, by SameFile
		if err := os.Chmod(path, 0600); err != nil {
			ln.Close()
			os.Remove(path)
			return nil, fmt.Errorf("chmod 0600: %w", err)
		}
		return ln, nil
	}
	stage, err := os.MkdirTemp(filepath.Dir(path), ".as")
	if err != nil {
		return nil, fmt.Errorf("creating the socket's staging directory: %w", err)
	}
	defer os.Remove(stage)
	staged := filepath.Join(stage, "s")
	ln, err := net.Listen("unix", staged)
	if err != nil {
		return nil, fmt.Errorf("listen: %w", err)
	}
	ln.(*net.UnixListener).SetUnlinkOnClose(false)
	if err = os.Chmod(staged, 0600); err == nil {
		err = os.Rename(staged, path)
	}
	if err != nil {
		ln.Close()
		os.Remove(staged)
		return nil, fmt.Errorf("placing the socket: %w", err)
	}
	return ln, nil
}

// Start creates path fresh at mode 0600 after checking DirSafe and serves handler
// on a dedicated http.Server. Only a stale socket at path is replaced (clearStale). Calling the returned close
// function shuts down the server and unlinks path if it is still this server's socket.
func Start(handler http.Handler, path string) (close func(), err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, fmt.Errorf("creating socket dir: %w", err)
	}
	if err := DirSafe(dir); err != nil {
		return nil, err
	}
	if err := clearStale(path, dialSocket); err != nil {
		return nil, err
	}
	ln, err := Listen(path)
	if err != nil {
		return nil, err
	}
	mine, _ := os.Lstat(path)
	sockSrv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	go func() {
		if err := sockSrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(os.Stderr, "admin socket %s: %v\n", path, err)
		}
	}()
	return func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = sockSrv.Shutdown(ctx)
		if cur, err := os.Lstat(path); err == nil && mine != nil && os.SameFile(mine, cur) {
			_ = os.Remove(path) // another server that took the path since is left its socket
		}
	}, nil
}

// clearStale makes path free for a new socket: nothing there, or a socket whose dial is refused (no listener behind it,
// as a server that died leaves), which it removes. Anything else is refused and nothing is deleted: a file that is not a
// socket is not this server's to delete, a socket that answers belongs to a running server, and any other dial error
// (a timeout, a full backlog, a permission error) can come from a running server too. dial tries one connection.
func clearStale(path string, dial func(path string) error) error {
	fi, err := os.Lstat(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("admin socket %s: %w", path, err)
	}
	if !isSocket(fi) {
		return fmt.Errorf("admin socket %s: a %s is already there, not a socket; choose another path or remove it yourself", path, fileKind(fi))
	}
	switch err := dial(path); {
	case err == nil:
		return fmt.Errorf("admin socket %s: another server is answering on it; stop it or choose another path", path)
	case !connRefused(err):
		return fmt.Errorf("admin socket %s: cannot tell whether a server still answers on it (%w); stop it or choose another path", path, err)
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("removing stale socket: %w", err)
	}
	return nil
}

// dialSocket is clearStale's dial: one connection to the socket at path, closed at once.
func dialSocket(path string) error {
	c, err := net.DialTimeout("unix", path, time.Second)
	if err == nil {
		_ = c.Close()
	}
	return err
}

// wsaeConnRefused is Winsock's WSAECONNREFUSED, which a dial of a socket file with no listener returns on Windows.
const wsaeConnRefused = syscall.Errno(10061)

// connRefused reports whether a dial error means no listener is behind the socket file.
func connRefused(err error) bool {
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	en, ok := errors.AsType[syscall.Errno](err)
	return ok && runtime.GOOS == "windows" && en == wsaeConnRefused
}

// isSocket reports whether fi is a Unix socket. Windows may not report an AF_UNIX file as one, so there anything but a
// regular file or a directory counts.
func isSocket(fi os.FileInfo) bool {
	if runtime.GOOS == "windows" {
		return !fi.Mode().IsRegular() && !fi.IsDir()
	}
	return fi.Mode().Type() == os.ModeSocket
}

func fileKind(fi os.FileInfo) string {
	switch {
	case fi.IsDir():
		return "directory"
	case fi.Mode().IsRegular():
		return "regular file"
	case fi.Mode()&os.ModeSymlink != 0:
		return "symlink"
	}
	return "file"
}
