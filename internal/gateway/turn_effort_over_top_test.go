package gateway

import (
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

// ompTurn is a Messages request as omp 19.4 sends it once its level was
// changed mid-thread: output_config.effort left where the thread began, and
// each change as an empty system message after the turn it came with.
func ompTurn(top string, messages ...string) []byte {
	return []byte(`{"model":"claude-opus-5-5","max_tokens":9000,"thinking":{"type":"adaptive","display":"summarized"},"output_config":{"effort":"` + top + `"},"messages":[` + strings.Join(messages, ",") + `]}`)
}

func turnLevel(effort string) string {
	return `{"role":"system","content":[],"output_config":{"effort":"` + effort + `"}}`
}

// A level changed mid-thread is the one the request is asked at: omp keeps
// output_config.effort at the thread's first, for the cache, and names the
// new one in a message. Read from the request's own first, a thread begun
// at high and switched to medium was served at high, and Routing showed
// high (omp sessions 01a22fec, 01a22b2d and 01a2315a, 12-01 to 12-06).
func TestTurnEffortBeatsTheRequestsOwn(t *testing.T) {
	for _, c := range []struct {
		name string
		body []byte
		want string
	}{
		{"changed once", ompTurn("high", rmsg("user", "a"), rmsg("assistant", "b"), rmsg("user", "c"), turnLevel("medium")), "medium"},
		{"the change further back", ompTurn("high", rmsg("user", "a"), turnLevel("max"), rmsg("assistant", "b"), rmsg("user", "c")), "max"},
		{"changed twice", ompTurn("high", rmsg("user", "a"), turnLevel("max"), rmsg("assistant", "b"), rmsg("user", "c"), turnLevel("low")), "low"},
		{"changed back", ompTurn("high", rmsg("user", "a"), turnLevel("low"), rmsg("assistant", "b"), rmsg("user", "c"), turnLevel("high")), "high"},
		{"never changed", ompTurn("xhigh", rmsg("user", "a"), rmsg("assistant", "b"), rmsg("user", "c")), "xhigh"},
		{"a system message with no level", ompTurn("xhigh", rmsg("user", "a"), `{"role":"system","content":[{"type":"text","text":"# Environment"}]}`), "xhigh"},
	} {
		if got := requestEffort(provider.Anthropic, c.body); got != c.want {
			t.Errorf("%s: requestEffort = %q, want %q", c.name, got, c.want)
		}
		if got := outputConfigEffort(c.body); got != c.want {
			t.Errorf("%s: outputConfigEffort = %q, want %q", c.name, got, c.want)
		}
		r, err := parseAnthropicRequest(c.body, false)
		if err != nil || r.Effort != c.want {
			t.Errorf("%s: parsed effort = %q (%v), want %q", c.name, r.Effort, err, c.want)
		}
	}
	// thinking turned off asks no level, whatever its messages carry
	off := []byte(strings.Replace(string(ompTurn("high", rmsg("user", "a"), turnLevel("medium"))), `{"type":"adaptive","display":"summarized"}`, `{"type":"disabled"}`, 1))
	if got := requestEffort(provider.Anthropic, off); got != "" {
		t.Errorf("thinking off: requestEffort = %q, want none", got)
	}
}

// A level magpie picks itself (a group's rule, a member fixed at one, the
// classifier's pick for the turn) is written where the agent's last change
// went too: left at the top alone, the turn's own would be read over it by
// the next magpie and by Anthropic. Earlier changes, the thread's prefix,
// stay as they came.
func TestOwnEffortPickGoesWhereTheTurnsWent(t *testing.T) {
	body := ompTurn("high", rmsg("user", "a"), turnLevel("max"), rmsg("assistant", "b"), rmsg("user", "c"), turnLevel("medium"))
	for name, out := range map[string][]byte{
		"withEffort":      withEffort(provider.Anthropic, body, "low"),
		"withFixedEffort": withFixedEffort(provider.Anthropic, body, "low"),
	} {
		if got := requestEffort(provider.Anthropic, out); got != "low" {
			t.Errorf("%s: asked at %q, want low: %s", name, got, out)
		}
		if got := gjson.GetBytes(out, "output_config.effort").String(); got != "low" {
			t.Errorf("%s: the request's own is %q, want low", name, got)
		}
		if got := gjson.GetBytes(out, "messages.#.output_config.effort").String(); got != `["max","low"]` {
			t.Errorf("%s: the turns' levels are %s, want the last alone changed", name, got)
		}
		if a, b := gjson.GetBytes(body, "messages.#.role").Raw, gjson.GetBytes(out, "messages.#.role").Raw; a != b {
			t.Errorf("%s: messages went from %s to %s", name, a, b)
		}
	}
	// a budget asked for: the level beside it, and the turn's
	budget := []byte(`{"model":"claude-opus-4-5","max_tokens":40000,"thinking":{"type":"enabled","budget_tokens":31999},"messages":[` + rmsg("user", "a") + `,` + turnLevel("high") + `]}`)
	if got := requestEffort(provider.Anthropic, withEffort(provider.Anthropic, budget, "low")); got != "low" {
		t.Errorf("a budget's request: asked at %q, want low", got)
	}
	// a request whose messages carry no level is changed at the top alone
	out := withEffort(provider.Anthropic, ompTurn("high", rmsg("user", "a")), "low")
	if got := gjson.GetBytes(out, "messages.#.output_config").Raw; got != "[]" || gjson.GetBytes(out, "output_config.effort").String() != "low" {
		t.Errorf("a request with no level in its messages: %s", out)
	}
}

// omp's change of level mid-thread goes on in the Claude Code that serves
// the thread, as a change in the request's own does (#5584): the run
// started at medium is asked the next turns at high, and at its own again
// once omp goes back.
func TestClaudeTUITurnEffortChangeGoesOnInItsRun(t *testing.T) {
	log := guardClaude(t)
	s := guardServer(t)
	conv := rmsg("user", "hi")
	code, text := tuiEffortTurn(t, s, conv, "medium")
	if code != 200 {
		t.Fatalf("%d %s", code, text)
	}
	for _, next := range []string{
		rmsg("user", "think harder") + "," + turnLevel("high"),
		rmsg("user", "and again"),
		rmsg("user", "that will do") + "," + turnLevel("medium"),
	} {
		conv += "," + rmsg("assistant", text) + "," + next
		if code, text = tuiEffortTurn(t, s, conv, "medium"); code != 200 {
			t.Fatalf("%d %s", code, text)
		}
	}
	starts, sent := claudeLog(t, log)
	if len(starts) != 1 || !strings.Contains(starts[0], "--effort medium") {
		t.Fatalf("started %d runs, want one at medium:\n%s", len(starts), strings.Join(starts, "\n"))
	}
	if got, want := strings.Join(sent, " "), `{} {"effort":"high"} {"effort":"high"} {}`; got != want {
		t.Fatalf("the turns' requests were asked at %s, want %s", got, want)
	}
}
