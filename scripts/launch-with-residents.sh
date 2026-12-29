#!/bin/sh
# launch-with-residents.sh ATTEMPTS CHAT_ID ENCODER_ID ENCODER_DIR VOICE_ID VOICE_DIR -- /absolute/native [args...]
# The helper preloads companions while the launchd PID execs the unchanged native command.
set -eu

report() {
    printf 'resident preload: %s\n' "$1" >&2
}

native_target() {
    host=
    port=
    shift
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --host)
                [ -z "$host" ] && [ "$#" -ge 2 ] && [ "$2" = 127.0.0.1 ] || return 1
                host=$2
                shift
                ;;
            --port)
                [ -z "$port" ] && [ "$#" -ge 2 ] || return 1
                port=$2
                case "$port" in ''|0*|*[!0-9]*|??????*) return 1 ;; esac
                [ "$port" -le 65535 ] || return 1
                shift
                ;;
            --host=*|--port=*|--) return 1 ;;
        esac
        shift
    done
    [ -n "$host" ] && [ -n "$port" ]
}

owned_listener() {
    kill -0 "$pid" 2>/dev/null || return 1
    if ! listeners=$(/usr/sbin/lsof -b -nP -w -S 2 -iTCP:"$port" -sTCP:LISTEN -Fpn 2>/dev/null); then
        [ -z "$listeners" ] && return 1
        return 2
    fi
    # lsof includes a file-descriptor row before the address, even with -Fpn.
    if ! printf '%s\n' "$listeners" | /usr/bin/awk -v owner="p$pid" -v target="n$host:$port" '
        NR == 1 && $0 == owner { owned = 1 }
        NR == 2 && $0 ~ /^f[0-9]+$/ { socket = 1 }
        NR == 3 && $0 == target { loopback = 1 }
        END { exit !(NR == 3 && owned && socket && loopback) }
    '; then
        return 2
    fi
}

request() {
    path=$1
    limit=$2
    shift 2
    owned_listener || return "$?"
    /usr/bin/curl -fsS --noproxy '*' --max-time "$limit" --max-filesize 1048576 \
        "$@" -- "$base$path" 2>/dev/null || return 1
}

catalog_check() {
    printf '%s\n' "$catalog" | "$jq" -e --arg id "$1" "$2" >/dev/null 2>&1
}

ready_default() {
    catalog_check "$chat" '.data[0] | .id == $id and .loaded == true and .state == "ready"'
}

ready_companion() {
    catalog_check "$1" '[.data[] | select(.id == $id)] |
        length == 1 and (.[0] | .loaded == true and .state == "ready")'
}

wait_for_chat() {
    remaining=$attempts
    while [ "$remaining" -gt 0 ]; do
        kill -0 "$pid" 2>/dev/null || return 1
        if catalog=$(request /v1/models 2); then
            if ready_default; then
                return 0
            fi
            if catalog_check "$chat" '.data[0] | .id != $id and .loaded == true and .state == "ready"'; then
                report 'configured chat is not the ready default'
                return 1
            fi
        elif [ "$?" -eq 2 ]; then
            report 'listener ownership mismatch'
            return 1
        fi
        remaining=$((remaining - 1))
        if [ "$remaining" -gt 0 ]; then
            /bin/sleep 2
        fi
    done
    report 'chat readiness not observed'
    return 1
}

load_companion() {
    model_id=$1
    model_dir=$2
    shift 2
    [ -f "$model_dir/config.json" ] || return 1
    body=$("$jq" -nc --arg model "$model_dir" '{model:$model,default:false}') || return 1
    reply=$(request /v1/load-model 90 -H 'Content-Type: application/json' "$@" --data-binary "$body") || return 1
    printf '%s\n' "$reply" | "$jq" -e --arg id "$model_id" \
        '.model.id == $id and .model.loaded == true' >/dev/null 2>&1
}

preload() {
    if [ ! -x "$jq" ]; then
        report 'jq unavailable'
        return 1
    fi
    wait_for_chat || return 1
    if ! ready_companion "$encoder"; then
        if ! load_companion "$encoder" "$encoder_dir" -H 'X-MLX-No-Eviction: true'; then
            report 'encoder load failed or unconfirmed'
            return 1
        fi
        if ! catalog=$(request /v1/models 2) || ! ready_default || ! ready_companion "$encoder"; then
            report 'encoder readiness not confirmed'
            return 1
        fi
    fi
    if ! ready_companion "$voice"; then
        if ! props=$(request /props 3) || ! printf '%s\n' "$props" |
            "$jq" -e '.memory.available_bytes | type == "number" and . > 8589934592' >/dev/null 2>&1; then
            report 'insufficient voice headroom'
            return 1
        fi
        if ! load_companion "$voice" "$voice_dir"; then
            report 'voice load failed or unconfirmed'
            return 1
        fi
        if ! catalog=$(request /v1/models 2) || ! ready_default ||
            ! ready_companion "$encoder" || ! ready_companion "$voice"; then
            report 'voice or companion readiness not confirmed'
            return 1
        fi
    fi
    if ! body=$("$jq" -nc --arg model "$voice" '{model:$model,warm_only:true}') ||
        ! reply=$(request /v1/audio/speech 25 -H 'Content-Type: application/json' --data-binary "$body") ||
        ! printf '%s\n' "$reply" | "$jq" -e '.warmed == true' >/dev/null 2>&1; then
        report 'preset warm failed or unconfirmed'
        return 1
    fi
    report 'reference warmed'
}

if [ "$#" -lt 8 ] || [ "$7" != -- ]; then
    report 'expected readiness attempts, three model identities, companion paths and a native command'
    exit 2
fi
attempts=$1
chat=$2
encoder=$3
encoder_dir=$4
voice=$5
voice_dir=$6
shift 7
case "$attempts" in ''|0*|*[!0-9]*|????*) attempts=0 ;; esac
if [ "$attempts" -lt 1 ] || [ "$attempts" -gt 150 ] ||
    [ -z "$chat" ] || [ -z "$encoder" ] || [ -z "$voice" ] ||
    [ "$chat" = "$encoder" ] || [ "$chat" = "$voice" ] || [ "$encoder" = "$voice" ]; then
    report 'invalid readiness attempts or model identities'
    exit 2
fi
for path in "$1" "$encoder_dir" "$voice_dir"; do
    case "$path" in
        /*) ;;
        *) report 'expected absolute native executable and companion paths'; exit 2 ;;
    esac
done
jq=/opt/homebrew/bin/jq
if [ ! -x "$1" ]; then
    report 'native executable unavailable'
    exit 2
fi
if ! native_target "$@"; then
    report 'expected one explicit loopback host and port'
    exit 2
fi
pid=$$
base=http://$host:$port
preload </dev/null &
exec "$@"
