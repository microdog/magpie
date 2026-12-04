package gateway

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

// A Claude member's reasoning cut short by its relay: the thinking block
// begun and never signed, then the relay's error (a harness-bridge
// upstream after 6.5 minutes of thinking, 2026-12-04).
var anthropicThoughtThenCut = sse(
	`event: message_start`+"\n"+`data: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":0}}}`,
	`event: content_block_start`+"\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
	`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"abandoned thought"}}`,
	`event: ping`+"\n"+`data: {"type":"ping"}`,
	`event: error`+"\n"+`data: {"type":"error","error":{"type":"api_error","message":"incomplete_native_stream"}}`)

// The same member's reasoning signed and its block stopped before the
// error.
var anthropicSignedThoughtThenCut = sse(
	`event: message_start`+"\n"+`data: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":0}}}`,
	`event: content_block_start`+"\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
	`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"abandoned thought"}}`,
	`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sigA"}}`,
	`event: content_block_stop`+"\n"+`data: {"type":"content_block_stop","index":0}`,
	`event: error`+"\n"+`data: {"type":"error","error":{"type":"api_error","message":"incomplete_native_stream"}}`)

// The next member's whole reply: signed reasoning, then its answer.
var anthropicSignedThoughtThenAnswered = sse(
	`event: message_start`+"\n"+`data: {"type":"message_start","message":{"id":"m2","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":0}}}`,
	`event: content_block_start`+"\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
	`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"completed thought"}}`,
	`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sigB"}}`,
	`event: content_block_stop`+"\n"+`data: {"type":"content_block_stop","index":0}`,
	`event: content_block_start`+"\n"+`data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`,
	`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"from b"}}`,
	`event: content_block_stop`+"\n"+`data: {"type":"content_block_stop","index":1}`,
	`event: message_delta`+"\n"+`data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}}`,
	`event: message_stop`+"\n"+`data: {"type":"message_stop"}`)

// Claude Code's ask of the group, and omp's: the same headers, omp's own
// first system line the only thing that tells them apart (claude_clones.go).
const (
	claudeCodeGroupAsk = `{"model":"group/g","max_tokens":10,"stream":true,"thinking":{"type":"adaptive"},"system":[{"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."}],"messages":[{"role":"user","content":"hi"}]}`
	ompGroupAsk        = `{"model":"group/g","max_tokens":10,"stream":true,"thinking":{"type":"adaptive"},"system":[{"type":"text","text":"You are omp's trusted coding assistant.\n\n# Engineering"}],"messages":[{"role":"user","content":"hi"}]}`
)

// thinkingSigned reads a Messages stream's thinking blocks in order, and
// whether each got a signature.
func thinkingSigned(t *testing.T, body string) []bool {
	t.Helper()
	at := map[int64]int{}
	var signed []bool
	for _, d := range dataOf(t, body) {
		i := gjson.Get(d, "index").Int()
		switch gjson.Get(d, "type").String() {
		case "content_block_start":
			if gjson.Get(d, "content_block.type").String() == "thinking" {
				at[i] = len(signed)
				signed = append(signed, gjson.Get(d, "content_block.signature").String() != "")
			}
		case "content_block_delta":
			if n, ok := at[i]; ok && gjson.Get(d, "delta.signature").String() != "" {
				signed[n] = true
			}
		}
	}
	return signed
}

// A trusted Claude member whose reasoning went through as it came and
// was cut short before its signature hands the reply over to the next
// member in the same stream, the block it left stopped with no signature
// and the next member's signed one after it. Claude Code sends that block
// back as it came and magpie leaves it out (withoutForeignThinking). omp
// sends an unsigned thinking block beside a signed one back as assistant
// text: the 20,554 characters a failed member had reasoned went upstream
// as the assistant's words in the next request, which was refused twice
// (2026-12-04, oh-my-pi #21745). omp's reply is therefore never joined
// over such a block: the error goes to it as it came, the next member
// isn't asked in this response, and omp asks again itself. Reasoning that
// was signed before the failure is still handed over, as is everybody
// else's.
func TestHandoverLeavesOmpNoUnsignedThinking(t *testing.T) {
	for _, c := range []struct {
		name, ask, cut string
		thought, says  string // the try's reasoning, and its failure's words
		joined         bool
	}{
		{"claude code, cut unsigned", claudeCodeGroupAsk, anthropicThoughtThenCut, "abandoned thought", "incomplete_native_stream", true},
		{"omp, cut unsigned", ompGroupAsk, anthropicThoughtThenCut, "abandoned thought", "incomplete_native_stream", false},
		{"omp, refused unsigned", ompGroupAsk, glmAnthropicThoughtThenRefused, "first thought", `"stop_reason":"refusal"`, false},
		{"omp, cut signed", ompGroupAsk, anthropicSignedThoughtThenCut, "abandoned thought", "incomplete_native_stream", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			fresh(t)
			a := &scripted{replies: []reply{
				{200, "text/event-stream", anthropicThoughtThenAnswered},
				{200, "text/event-stream", anthropicThoughtThenAnswered},
				{200, "text/event-stream", anthropicThoughtThenAnswered},
				{200, "text/event-stream", c.cut},
			}}
			scriptedOn(t, "a", provider.Anthropic, a)
			pa, err := provider.Find("a")
			if err != nil {
				t.Fatal(err)
			}
			pa.Models = []string{"claude-opus-5-5"}
			if err := provider.Save(*pa); err != nil {
				t.Fatal(err)
			}
			b := &scripted{replies: []reply{{200, "text/event-stream", anthropicSignedThoughtThenAnswered}}}
			scriptedOn(t, "b", provider.Anthropic, b)
			refusalGroup(t, "a/claude-opus-5-5", "b/m")
			s := New()
			send := func() (int, string) {
				req := httptest.NewRequest("POST", "/v1/messages?beta=true", strings.NewReader(c.ask))
				req.Header.Set("User-Agent", "claude-cli/2.1.325 (external, cli)")
				rec := httptest.NewRecorder()
				s.Handler().ServeHTTP(rec, req)
				return rec.Code, rec.Body.String()
			}
			for i := range thoughtCleanMost {
				if code, body := send(); code != 200 || !strings.Contains(body, "from a") {
					t.Fatalf("warm-up %d: %d %s (a %d)", i+1, code, body, a.n)
				}
			}
			code, body := send()
			if agent := lastRoute(s).Agent; (agent == "omp") != (c.ask == ompGroupAsk) {
				t.Fatalf("the request was told as %q's", agent)
			}
			// trusted: the reasoning went through as it came
			if code != 200 || a.n != thoughtCleanMost+1 || !strings.Contains(body, c.thought) {
				t.Fatalf("%d (a %d, b %d): %s", code, a.n, b.n, body)
			}
			signed := thinkingSigned(t, body)
			if !c.joined {
				// the failure as it came, nothing of the next member's after it
				if b.n != 0 || strings.Contains(body, "from b") || strings.Contains(body, "completed thought") {
					t.Fatalf("the next member's reply was joined after reasoning with no signature (b %d): %s", b.n, body)
				}
				if !strings.Contains(body, c.says) {
					t.Fatalf("the member's failure (%s) didn't reach the agent: %s", c.says, body)
				}
				if len(signed) != 1 || signed[0] {
					t.Fatalf("thinking blocks signed %v, want the one cut short alone: %s", signed, body)
				}
				return
			}
			if b.n != 1 || !strings.Contains(body, "from b") || strings.Contains(body, c.says) {
				t.Fatalf("the next member's reply didn't follow in the same stream (b %d): %s", b.n, body)
			}
			if n := strings.Count(body, "event: message_start"); n != 1 {
				t.Fatalf("%d messages begun, want the one reply: %s", n, body)
			}
			want := []bool{c.cut == anthropicSignedThoughtThenCut, true}
			if len(signed) != 2 || signed[0] != want[0] || signed[1] != want[1] {
				t.Fatalf("thinking blocks signed %v, want %v: %s", signed, want, body)
			}
		})
	}
}
