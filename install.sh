#!/bin/sh
# Download, verify, and install without gh or sudo. curl ... | sh
# Environment: VERSION, PREFIX, VORK_REPO, VORK_DOWNLOAD_BASE; VORK_SKIP_SETUP=1 skips `vork setup` (GPU-free CI);
# VORK_MODIFY_PATH=1 opts a custom PREFIX into startup-file edits; VORK_NO_MODIFY_PATH=1 always disables edits.
# Keep the call in a final compound command so a partial download cannot run it with missing arguments.
install_vork() {
set -eu
# npm delivers the archive tree and executable in separate exact-version packages.
if [ "${1:-}" = --npm-engine ]; then
    [ "$#" = 3 ] && [ -f "$2" ] && [ -d "$3" ] || exit 2
    [ -f "$3/vork" ] && return
    if ln "$2" "$3/vork" 2>/dev/null; then return; fi
    [ -f "$3/vork" ] && return
    scratch=$(mktemp -d "$3/.engine-XXXXXXXX")
    trap 'rm -rf "$scratch"' EXIT
    cp -p "$2" "$scratch/vork"
    mv -f "$scratch/vork" "$3/vork"
    return
fi
repo=${VORK_REPO:-voyager-so/vork}
# Default version is generated from Cargo.toml by scripts/sync-version.
version=${VERSION:-0.9.1}
default_prefix=$HOME/.local
prefix=${PREFIX:-"$default_prefix"}
# POSIX shell literals for copy/paste, including embedded quotes and $/backticks.
shell_quote() {
    printf "'"
    printf '%s' "$1" | sed "s/'/'\\\\''/g"
    printf "'"
}
dry_run=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --help) echo 'Usage: install.sh [--dry-run]'; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$version" in *[!A-Za-z0-9._-]*|'') echo 'Invalid VERSION' >&2; exit 2;; esac
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        platform=darwin-arm64
        macos=$(sw_vers -productVersion 2>/dev/null || true)
        if ! awk -v v="$macos" 'BEGIN {split(v,a,"."); exit !(a[1] ~ /^[0-9]+$/ && a[1]>=15)}'; then
            # dist/macos-minimum.txt owns this floor: every packaged Mach-O file is built for and checked against it.
            echo "Requires Apple Silicon macOS 15+ (the deployment target of the packaged binaries and libraries); found ${macos:-unknown}. Nothing was downloaded." >&2
            exit 1
        fi ;;
    Linux-x86_64)
        platform=linux-x64
        glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
        if ! awk -v v="$glibc" 'BEGIN {split(v,a,"."); exit !(a[1]>2 || (a[1]==2 && a[2]>=35))}'; then
            echo "Requires glibc 2.35+; found ${glibc:-unknown}" >&2; exit 1
        fi ;;
    *) echo 'Supported platforms: Apple Silicon macOS and Linux x64' >&2; exit 1 ;;
esac
archive="vork-${version}-${platform}.tar.gz"
# A release also carries the same tree as a smaller .tar.xz. Reading it needs the xz program, or a tar
# that decodes xz itself (bsdtar with liblzma, which macOS ships); otherwise the .tar.gz is used.
compact="vork-${version}-${platform}.tar.xz"
unxz=''
if command -v xz >/dev/null 2>&1; then unxz=xz
elif tar --version 2>/dev/null | grep liblzma >/dev/null; then unxz=tar; fi
base=${VORK_DOWNLOAD_BASE:-"https://github.com/$repo/releases/download/v$version"}
base=${base%/}
# A downloaded installer can accompany an archive; piped installs still download.
physical_dir() (
    CDPATH= cd -P -- "$1" && pwd -P && printf .
)
pwd_end='
.'
installer_dir=
if [ -f "$0" ]; then
    case "$0" in */*) script_parent=${0%/*} ;; *) script_parent=. ;; esac
    installer_dir=$(physical_dir "${script_parent:-/}")
    installer_dir=${installer_dir%"$pwd_end"}
fi
# A downloaded installer beside an archive installs that archive: the .tar.xz when it is there and readable.
bundled=''
if [ -n "$installer_dir" ]; then
    if [ -n "$unxz" ] && [ -f "$installer_dir/$compact" ]; then bundled=$compact
    elif [ -f "$installer_dir/$archive" ]; then bundled=$archive; fi
fi
if "$dry_run"; then
    if [ -n "$bundled" ]; then printf 'Archive: %s/%s\n' "$installer_dir" "$bundled"; source_base=$installer_dir
    elif [ -n "$unxz" ]; then printf 'Archive: %s/%s (or %s when the release has no .tar.xz)\n' "$base" "$compact" "$archive"; source_base=$base
    else printf 'Archive: %s/%s\n' "$base" "$archive"; source_base=$base; fi
    printf 'Checksums: %s/SHA256SUMS\nBinary: %s/bin/vork\n' "$source_base" "$prefix"
    exit 0
fi
refuse_path() {
    echo "Cannot install vork at $1. Choose another PREFIX, such as ~/.local/vork, or move the conflicting path." >&2
    exit 1
}
path_exists() { [ -e "$1" ] || [ -L "$1" ]; }
check_path_name() {
    case "$1" in *'
'*)
        echo 'Cannot install vork: PREFIX and its resolved directories must not contain a newline.' >&2
        exit 1 ;;
    esac
    if printf '%s\n' "$1" | LC_ALL=C grep -q '[[:cntrl:]]'; then
        echo 'Cannot install vork: PREFIX and its resolved directories must not contain control characters.' >&2
        exit 1
    fi
}
# Resolve the existing ancestor physically and append only missing directory components.
resolve_directory() (
    directory=$1
    while [ "$directory" != / ] && [ "${directory%/}" != "$directory" ]; do directory=${directory%/}; done
    if [ -d "$directory" ]; then
        physical=$(physical_dir "$directory") || refuse_path "$directory"
        physical=${physical%"$pwd_end"}
        check_path_name "$physical"
        printf '%s' "$physical"
    elif path_exists "$directory"; then
        printf 'Cannot install vork: %s is not a usable directory. Choose another PREFIX.\n' "$directory" >&2
        exit 1
    else
        name=${directory##*/}
        case "$name" in .|..) refuse_path "$directory" ;; esac
        parent=${directory%/*}
        parent=$(resolve_directory "${parent:-/}") || exit 1
        printf '%s/%s' "${parent%/}" "$name"
    fi
)
check_writable_directory() (
    directory=$1
    while ! path_exists "$directory"; do
        directory=${directory%/*}
        directory=${directory:-/}
    done
    if [ ! -d "$directory" ] || [ ! -w "$directory" ] || [ ! -x "$directory" ]; then
        printf 'Cannot install vork: %s needs a writable directory at %s. Choose another PREFIX.\n' "$1" "$directory" >&2
        exit 1
    fi
)
vork_tree() {
    [ -d "$1" ] && [ ! -L "$1" ] &&
        [ -f "$1/vork" ] && [ ! -L "$1/vork" ] &&
        { { [ -f "$1/.vork-installed" ] && [ ! -L "$1/.vork-installed" ] &&
            grep -Fqx vork "$1/.vork-installed"; } ||
          { [ -f "$1/sdk/package.json" ] && [ ! -L "$1/sdk" ] && [ ! -L "$1/sdk/package.json" ] &&
            grep -Eq '^[[:space:]]*"name"[[:space:]]*:[[:space:]]*"@voyager-so/vork"[[:space:]]*,?[[:space:]]*$' "$1/sdk/package.json"; }; }
}
launcher_matches() {
    [ -L "$launcher" ] || return 1
    target=$(readlink "$launcher" && printf .) || return 1
    [ "$target" = "$installed/vork$pwd_end" ] || [ "$target" = "$prefix/lib/vork/vork$pwd_end" ]
}
owns_retirement() {
    [ -d "$pending" ] && [ ! -L "$pending" ] &&
        [ -f "$pending/owner" ] && [ ! -L "$pending/owner" ] &&
        grep -Fqx vork "$pending/owner"
}
refuse_retirement() {
    echo "Unrecognized installer backup at $pending. Move it out of the way and retry." >&2
    exit 1
}
save_retirement_slot() {
    # The receipt identifies the slot. Preserve it along with any other files.
    scratch=$(mktemp -d "$lib/.vork-slot.XXXXXX") || return 1
    mv "$pending" "$scratch/" || return 1
    echo "Files from the installer backup directory are kept at $scratch/.vork-previous." >&2
}
save_retirement() {
    path_exists "$pending" || return 0
    owns_retirement || refuse_retirement
    if ! path_exists "$pending/vork"; then
        save_retirement_slot
        return
    fi
    vork_tree "$pending/vork" || refuse_retirement
    saved=$(mktemp -d "$lib/.vork-saved.XXXXXX") || return 1
    mv "$pending" "$saved/" || return 1
    echo "Previous vork installation kept at $saved/.vork-previous/vork."
}
# Move a tree named vork to its live path without replacing a collision.
# mv -n can return success without moving anything.
publish_runtime() {
    mv -n "$1" "$lib/" && ! path_exists "$1"
}
check_destinations() {
    previous=''
    if path_exists "$launcher"; then launcher_matches || refuse_path "$launcher"; fi
    if path_exists "$installed"; then
        vork_tree "$installed" || refuse_path "$installed"
    fi
    if path_exists "$pending"; then
        owns_retirement || refuse_retirement
        if path_exists "$pending/vork"; then vork_tree "$pending/vork" || refuse_retirement
        elif ! path_exists "$installed"; then refuse_retirement; fi
        return
    fi
    # v0.8.0 and the intervening installers used this backup layout.
    if path_exists "$installed"; then return; fi
    for backup in "$lib"/.vork-old.*; do
        if [ ! -L "$backup" ] && vork_tree "$backup/vork"; then
            [ -z "$previous" ] || refuse_path "$installed"
            previous=$backup
        fi
    done
}
recover_install() {
    if path_exists "$installed"; then
        save_retirement
        return
    fi
    if path_exists "$pending"; then
        owns_retirement && vork_tree "$pending/vork" || refuse_retirement
        publish_runtime "$pending/vork" || refuse_path "$installed"
        save_retirement_slot
        return
    fi
    if [ -n "$previous" ]; then
        publish_runtime "$previous/vork" || refuse_path "$installed"
        rmdir "$previous" 2>/dev/null || true
    fi
}
# Preflight all install paths before creating directories, recovering or fetching.
# Default shell profiles use the original $HOME spelling. Validate it before
# resolving symlinks, and validate the physical directories in resolve_directory.
check_path_name "$prefix"
original_dir=$(physical_dir .) || refuse_path "$prefix"
original_dir=${original_dir%"$pwd_end"}
case "$prefix" in /*) ;; *) prefix="${original_dir%/}/$prefix" ;; esac
check_path_name "$prefix"
prefix=$(resolve_directory "$prefix")
[ "$prefix" != / ] || refuse_path "$prefix"
lib=$(resolve_directory "$prefix/lib")
bin=$(resolve_directory "$prefix/bin")
modify_path=true
if [ "${VORK_NO_MODIFY_PATH:-}" = 1 ] || { [ -n "${PREFIX:-}" ] && [ "${VORK_MODIFY_PATH:-}" != 1 ]; }; then
    modify_path=false
fi
path_bin=$prefix/bin
[ -n "${PREFIX:-}" ] || path_bin=$default_prefix/bin
path_separator=false
for directory in "$path_bin" "$bin"; do
    case "$directory" in *:*)
        if "$modify_path"; then
            printf "Cannot add %s to PATH because ':' is a PATH separator. Choose another PREFIX or set VORK_NO_MODIFY_PATH=1.\n" "$directory" >&2
            exit 1
        fi
        path_separator=true ;;
    esac
done
[ "$lib" != "$bin" ] || refuse_path "$bin/vork"
installed=${lib%/}/vork
launcher=${bin%/}/vork
pending=${lib%/}/.vork-previous
check_writable_directory "$lib"
check_writable_directory "$bin"
if [ -d "$lib" ] && [ ! -r "$lib" ]; then refuse_path "$lib"; fi

command -v curl >/dev/null 2>&1 || { echo 'vork install needs curl; install it and run this again.' >&2; exit 1; }
case "$platform" in
    darwin-*) lock_command=lockf ;;
    *) lock_command=flock ;;
esac
command -v "$lock_command" >/dev/null 2>&1 || { echo "vork install needs $lock_command for its install lock." >&2; exit 1; }

work=''
stage=''
link_stage=''
retired=''
publishing_runtime=false
publishing_launcher=false
lib_ancestor=$lib
while [ ! -d "$lib_ancestor" ]; do
    lib_ancestor=${lib_ancestor%/*}
    lib_ancestor=${lib_ancestor:-/}
done
if [ "$lib_ancestor" != "$lib" ]; then
    # With no library directory, only the launcher can be occupied. Check it
    # before creating the directory needed for the lock.
    if path_exists "$launcher"; then launcher_matches || refuse_path "$launcher"; fi
    mkdir -p "$lib"
fi
# Lock the physical library directory itself, including when lib is shared
# through a symlink. The kernel releases the lock on exit or interruption.
CDPATH= cd -P -- "$lib" || refuse_path "$lib"
exec 9<.
if [ "$lock_command" = lockf ]; then lockf -s -t 0 9 && locked=true || locked=false
else flock -n 9 && locked=true || locked=false; fi
if ! "$locked"; then
    printf 'Cannot lock %s: another vork installer may be using this PREFIX. Retry when it finishes.\n' "$lib" >&2
    exit 1
fi
# A failed installer may have removed an empty library directory while this
# invocation was opening it. Only use the lock if the path still names it.
[ . -ef "$lib" ] || refuse_path "$lib"
CDPATH= cd -P -- "$original_dir" || exit 1

cleanup() {
    # If the runtime rename completed before a signal, the pair is published.
    committed=false
    if "$publishing_runtime" && ! path_exists "$staged"; then committed=true; fi
    if ! "$committed" && "$publishing_launcher" && ! path_exists "$link_stage/vork" && launcher_matches; then
        rm -f "$launcher" || true
    fi
    if [ -n "$retired" ]; then
        if "$committed"; then
            if ! save_retirement; then
                echo "The previous installation is preserved at $retired/vork." >&2
            fi
        elif owns_retirement && vork_tree "$retired/vork"; then
            if publish_runtime "$retired/vork"; then
                save_retirement_slot || true
            else
                echo "Could not restore the previous install; it is preserved at $retired/vork" >&2
            fi
        elif owns_retirement && ! path_exists "$retired/vork"; then
            save_retirement_slot || true
        fi
    fi
    if [ -n "$stage" ] && ! rmdir "$stage" 2>/dev/null; then
        echo "Unpublished vork staging tree kept at $stage." >&2
    fi
    if [ -n "$link_stage" ]; then
        if [ -L "$link_stage/vork" ]; then rm -f "$link_stage/vork" || true; fi
        rmdir "$link_stage" 2>/dev/null || true
    fi
    if [ -n "$work" ]; then rm -rf "$work" || true; fi
    # On pre-publication failure, remove only empty directories created for
    # locking. Keep the lock held until this cleanup is done.
    directory=$lib
    while [ "$directory" != "$lib_ancestor" ]; do
        rmdir "$directory" 2>/dev/null || break
        directory=${directory%/*}
        directory=${directory:-/}
    done
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
check_destinations
recover_install
work=$(mktemp -d)
fetch() {
    curl -fL --connect-timeout 30 --speed-limit 1024 --speed-time 120 --retry 3 "$base/$1" -o "$work/$1" || {
        echo "Could not download $base/$1" >&2
        echo "Nothing was installed. Check free space in $work, your connection (downloads stop after 120 seconds below 1 KiB/s), and that vork $version has this file: https://github.com/$repo/releases" >&2
        exit 1
    }
}
if [ -n "$bundled" ]; then
    archive=$bundled
    echo "Using bundled archive: $installer_dir/$archive"
    [ -f "$installer_dir/SHA256SUMS" ] || { echo 'Bundled archive requires SHA256SUMS beside install.sh' >&2; exit 1; }
    cp "$installer_dir/$archive" "$work/$archive"
    cp "$installer_dir/SHA256SUMS" "$work/SHA256SUMS"
else
    # The checksum list says which archives this release has; releases before 0.6.0 have no .tar.xz.
    fetch SHA256SUMS
    if [ -n "$unxz" ] && awk -v name="$compact" '$2 == name || $2 == "*" name {found = 1} END {exit !found}' "$work/SHA256SUMS"; then
        archive=$compact
    fi
    fetch "$archive"
fi
# Run as root, tar gives extracted files the owner recorded in the archive, which fails where that
# chown is denied (rootless containers and other user namespaces). Keep the installing user as owner.
# GNU tar, bsdtar and busybox take --no-same-owner; -o is the short form busybox builds without long
# options take. Try each on an empty archive (one zero block); a tar that takes neither extracts as before.
owner_flag=''
for flag in --no-same-owner -o; do
    if dd if=/dev/zero bs=1024 count=1 2>/dev/null | tar -x "$flag" -f - 2>/dev/null; then owner_flag=$flag; break; fi
done
# List or extract the verified archive ($1 is t or x; further arguments go to tar).
unpack() {
    mode=$1; shift
    # Only extraction takes the owner flag; bsdtar refuses -o when listing.
    if [ "$mode" = x ] && [ -n "$owner_flag" ]; then set -- "$owner_flag" "$@"; fi
    case "$archive" in
        *.tar.gz) tar "-${mode}zf" "$work/$archive" "$@" ;;
        *) if [ "$unxz" = xz ]; then xz -dc "$work/$archive" | tar "-${mode}f" - "$@"
           else tar "-${mode}Jf" "$work/$archive" "$@"; fi ;;
    esac
}
(
    cd "$work" || exit 1
    awk -v name="$archive" '$2 == name || $2 == "*" name {print}' SHA256SUMS > selected.sha256
    [ "$(wc -l < selected.sha256 | tr -d ' ')" = 1 ] || { echo "Missing or ambiguous checksum for $archive; nothing was installed." >&2; exit 1; }
    if command -v sha256sum >/dev/null 2>&1; then sha256sum -c selected.sha256 || exit 2
    else shasum -a 256 -c selected.sha256 || exit 2; fi
) || {
    status=$?
    if [ "$status" = 2 ]; then echo "Checksum mismatch for $archive: the download is damaged or altered. Nothing was installed; run this again." >&2; fi
    exit 1
}
# Refuse traversal paths before extracting a verified archive.
if unpack t | LC_ALL=C grep -E '(^/|(^|/)\.\.(/|$))' >/dev/null; then
    echo 'Unsafe archive path' >&2; exit 1
fi
# Stage on the runtime's filesystem so publication is a rename.
mkdir -p "$bin"
stage=$(mktemp -d "$lib/.vork-new.XXXXXX")
staged=$stage/vork
mkdir "$staged"
if ! unpack x -C "$staged" 2>"$work/extract.log"; then
    echo "Could not extract vork into $staged; the existing install was not changed. The extractor reported:" >&2
    head -n 8 "$work/extract.log" >&2
    echo "If that does not name the cause, it may be too little free space on $prefix (the expanded release must fit beside the existing install; the download also occupies $work) or no write permission there." >&2
    exit 1
fi
chmod 755 "$staged"
if "$staged/vork" --version >"$work/version.log" 2>&1; then :
else
    status=$?
    if [ "$status" = 126 ]; then
        echo "Cannot execute $staged/vork. Check executable permissions and whether $prefix is mounted noexec; choose an executable filesystem with PREFIX. The existing install was not changed." >&2
    else
        echo "This vork build could not start (exit $status); check the native error below for missing runtime libraries or platform incompatibility. The existing install was not changed." >&2
    fi
    cat "$work/version.log" >&2
    exit 1
fi
if path_exists "$staged/.vork-installed"; then echo 'Unsafe archive path' >&2; exit 1; fi
printf 'vork\n' > "$staged/.vork-installed"
# Publish the launcher first. Its target becomes live when the runtime rename
# succeeds. Cleanup removes a newly published link if that rename fails.
if path_exists "$launcher"; then
    launcher_matches || refuse_path "$launcher"
else
    link_stage=$(mktemp -d "$bin/.vork-link.XXXXXX")
    ln -s "$installed/vork" "$link_stage/vork"
    publishing_launcher=true
    mv -n "$link_stage/vork" "$bin/" && ! path_exists "$link_stage/vork" || refuse_path "$launcher"
fi
if path_exists "$installed"; then
    vork_tree "$installed" || refuse_path "$installed"
    mkdir "$stage/.vork-previous"
    printf 'vork\n' > "$stage/.vork-previous/owner"
    mv -n "$stage/.vork-previous" "$lib/"
    if path_exists "$stage/.vork-previous"; then refuse_retirement; fi
    retired=$pending
    mv "$installed" "$retired/vork"
fi
publishing_runtime=true
publish_runtime "$staged" || refuse_path "$installed"
"$launcher" --version

# Let new shells find vork. Custom prefixes require explicit opt-in.
quoted_exe=$(shell_quote "$prefix/bin/vork")
quoted_bin=$(shell_quote "$prefix/bin")
path_line="export PATH=$quoted_bin:\"\$PATH\""
path_note=''
if "$path_separator"; then
    path_note="Call vork directly: $quoted_exe"
elif ! "$modify_path"; then
    case ":$PATH:" in
        *":$prefix/bin:"*) ;;
        *) path_note="Add vork to PATH by putting this in your shell startup file:
  $path_line" ;;
    esac
else
    if [ -z "${PREFIX:-}" ]; then path_line='export PATH="$HOME/.local/bin:$PATH"'; fi
    case "${SHELL:-}" in
        # Every zsh reads .zshenv; .zshrc is interactive only.
        */zsh) rc_files="${ZDOTDIR:-$HOME}/.zshenv" ;;
        */bash)
            # Interactive shells read .bashrc. Login shells read only the first of these, and a stock
            # .bashrc returns early when not interactive, so the login file needs the line as well.
            if [ -e "$HOME/.bash_profile" ]; then login_rc="$HOME/.bash_profile"
            elif [ -e "$HOME/.bash_login" ]; then login_rc="$HOME/.bash_login"
            elif [ -e "$HOME/.profile" ] || [ "$(uname -s)" != Darwin ]; then login_rc="$HOME/.profile"
            else login_rc="$HOME/.bash_profile"; fi
            rc_files="$HOME/.bashrc
$login_rc" ;;
        */fish)
            rc_files="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/vork.fish"
            if [ -n "${PREFIX:-}" ]; then path_line="fish_add_path -g $quoted_bin"
            else path_line='fish_add_path -g "$HOME/.local/bin"'; fi
            mkdir -p "$(dirname "$rc_files")" 2>/dev/null || true ;;
        *) rc_files="$HOME/.profile" ;;
    esac
    added=''
    failed=''
    while IFS= read -r rc; do
        if [ -f "$rc" ] && grep -Fqx "$path_line" "$rc"; then added="$added $rc"; continue; fi
        if printf '\n# Added by the vork installer\n%s\n' "$path_line" >> "$rc" 2>/dev/null; then added="$added $rc"
        else failed="$failed $rc"; fi
    done <<RC_FILES
$rc_files
RC_FILES
    if [ -n "$added" ]; then path_note="New shells that read$added find vork. In this shell, or one that reads none of those (such as plain \`bash -c\`), run:
  $path_line
or call it directly: $quoted_exe"; fi
    if [ -n "$failed" ]; then path_note="${path_note:+$path_note
}Could not write$failed. Put this in your shell startup file:
  $path_line"; fi
fi

if [ "${VORK_SKIP_SETUP:-}" = 1 ]; then
    echo 'Skipping vork setup (VORK_SKIP_SETUP=1); run `vork setup` before rendering.'
else
    echo 'Preparing shaders for this GPU; native progress reports the current phase...'
    VORK_DOWNLOAD_BASE="$base" "$launcher" setup || {
        echo "vork is installed at $prefix/bin/vork, but setup failed. Follow the report above, then run: $quoted_exe setup" >&2
        if [ -n "$path_note" ]; then printf '%s\n' "$path_note" >&2; fi
        exit 1
    }
fi
echo "Installed to $prefix/bin/vork."
if [ -n "$path_note" ]; then printf '%s\n' "$path_note"; fi
}
{ install_vork "$@"; }
