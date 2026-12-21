package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// External API request formats the Router can build and read.
const (
	ExternalAPIRequestFormatPinecone      = "pinecone"
	ExternalAPIRequestFormatWeaviate      = "weaviate"
	ExternalAPIRequestFormatElasticsearch = "elasticsearch"
	ExternalAPIRequestFormatCustom        = "custom"
)

// MaxExternalAPIResponseBytes caps max_response_bytes. A larger cap would let
// one response hold an unbounded share of the Router's memory.
const MaxExternalAPIResponseBytes int64 = 64 << 20

type requestTemplateValue int

const (
	requestTemplateQuery requestTemplateValue = iota
	requestTemplateTopK
	requestTemplateThreshold
)

var requestTemplatePlaceholders = []struct {
	text  string
	value requestTemplateValue
}{
	{"{{.Query}}", requestTemplateQuery},
	{"${user_content}", requestTemplateQuery},
	{"{{.TopK}}", requestTemplateTopK},
	{"${top_k}", requestTemplateTopK},
	{"{{.Threshold}}", requestTemplateThreshold},
	{"${threshold}", requestTemplateThreshold},
}

// RenderExternalAPIRequestTemplate builds a custom external API request from
// its JSON template. A placeholder inside a JSON string writes its value as
// text of that string, escaped. A placeholder outside a string writes a JSON
// value: the query as a string, top_k as an integer and the threshold as a
// number. Values are written once and never rescanned, so a query cannot add
// a field, end a string or name another placeholder. A placeholder may not
// form an object key. The rendered document must be one JSON value.
func RenderExternalAPIRequestTemplate(template, query string, topK int, threshold float64) ([]byte, error) {
	if strings.TrimSpace(template) == "" {
		return nil, fmt.Errorf("request template is required for custom format")
	}
	values := [...]string{
		requestTemplateQuery:     query,
		requestTemplateTopK:      strconv.Itoa(topK),
		requestTemplateThreshold: strconv.FormatFloat(threshold, 'f', 3, 64),
	}
	var out bytes.Buffer
	inString, escaped, filled := false, false, false
	for i := 0; i < len(template); {
		c := template[i]
		if inString && escaped {
			escaped = false
		} else if inString && c == '\\' {
			escaped = true
		} else if c == '"' {
			out.WriteByte(c)
			i++
			if inString && filled && nextNonSpace(template, i) == ':' {
				return nil, fmt.Errorf("custom request template places a placeholder in an object key")
			}
			inString, filled = !inString, false
			continue
		} else if value, n := requestTemplatePlaceholderAt(template, i); n > 0 {
			i += n
			if inString {
				out.WriteString(jsonStringContent(values[value]))
				filled = true
				continue
			}
			if value == requestTemplateQuery {
				out.WriteString(`"` + jsonStringContent(values[value]) + `"`)
			} else {
				out.WriteString(values[value])
			}
			if nextNonSpace(template, i) == ':' {
				return nil, fmt.Errorf("custom request template places a placeholder in an object key")
			}
			continue
		} else if n := keptEnvReferenceAt(template, i); !inString && n > 0 {
			// Only a config read without expansion still holds a reference;
			// it stands for the value the loading process writes there.
			out.WriteString(`"` + jsonStringContent(template[i:i+n]) + `"`)
			i += n
			continue
		}
		out.WriteByte(c)
		i++
	}
	body := out.Bytes()
	var document json.RawMessage
	if err := json.Unmarshal(body, &document); err != nil {
		return nil, fmt.Errorf("custom request template is not valid JSON: %w", err)
	}
	return body, nil
}

// ValidateExternalAPIRequestTemplate checks a custom request template as the
// Router renders it. The query is always written as encoded string data, so
// its value cannot change whether the template renders valid JSON. top_k and
// the threshold come from the validated config.
func ValidateExternalAPIRequestTemplate(template string) error {
	_, err := RenderExternalAPIRequestTemplate(template, "query", 1, 0)
	return err
}

func requestTemplatePlaceholderAt(template string, i int) (requestTemplateValue, int) {
	for _, placeholder := range requestTemplatePlaceholders {
		if strings.HasPrefix(template[i:], placeholder.text) {
			return placeholder.value, len(placeholder.text)
		}
	}
	return 0, 0
}

func nextNonSpace(s string, i int) byte {
	for ; i < len(s); i++ {
		switch s[i] {
		case ' ', '\t', '\n', '\r':
		default:
			return s[i]
		}
	}
	return 0
}

// jsonStringContent returns value encoded as the inside of a JSON string.
func jsonStringContent(value string) string {
	var buf bytes.Buffer
	encoder := json.NewEncoder(&buf)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value)
	encoded := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	return string(encoded[1 : len(encoded)-1])
}

// envReferenceAt returns the length of the environment reference that starts
// at s[i], as envExpander reads one, or 0.
func envReferenceAt(s string, i int) int {
	if s[i] != '$' || i+1 >= len(s) {
		return 0
	}
	if s[i+1] == '{' {
		end := strings.IndexByte(s[i+2:], '}')
		if end < 0 {
			return 0
		}
		name, _, _ := strings.Cut(s[i+2:i+2+end], "-")
		if !envName.MatchString(strings.TrimSuffix(name, ":")) {
			return 0
		}
		return end + 3
	}
	end := i + 1
	for end < len(s) && isEnvNameByte(s[end]) {
		end++
	}
	if !envName.MatchString(s[i+1 : end]) {
		return 0
	}
	return end - i
}

// keptEnvReferenceAt returns the length of an environment reference kept as
// written at s[i], including a $$ escape before it, or 0.
func keptEnvReferenceAt(s string, i int) int {
	if strings.HasPrefix(s[i:], "$$") {
		if n := envReferenceAt(s, i+1); n > 0 {
			return n + 1
		}
		return 0
	}
	return envReferenceAt(s, i)
}

// requestTemplateEnvValue encodes an environment value written into a request
// template as JSON data. Inside a string it is escaped text of that string.
// Outside one, a value that is exactly one JSON value stays that value and
// any other value becomes a JSON string. A whole JSON value cannot close the
// structure around it, so a value never changes the request's structure.
// Either way each $ and { inside string data is written as a \u escape, so the
// renderer never reads a placeholder in an environment value.
func requestTemplateEnvValue(value string, inString bool) string {
	if inString {
		return hideTemplateMarkers(jsonStringContent(value), true)
	}
	if strings.TrimSpace(value) != "" && json.Valid([]byte(value)) {
		return hideTemplateMarkers(value, false)
	}
	return `"` + hideTemplateMarkers(jsonStringContent(value), true) + `"`
}

// hideTemplateMarkers rewrites $ and { inside the JSON strings of encoded,
// which starts inside a string when inString is set, as \u escapes. The
// decoded data is unchanged.
func hideTemplateMarkers(encoded string, inString bool) string {
	var out strings.Builder
	escaped := false
	for i := 0; i < len(encoded); i++ {
		c := encoded[i]
		switch {
		case escaped:
			escaped = false
		case inString && c == '\\':
			escaped = true
		case c == '"':
			inString = !inString
		case inString && c == '$':
			out.WriteString(`\u0024`)
			continue
		case inString && c == '{':
			out.WriteString(`\u007b`)
			continue
		}
		out.WriteByte(c)
	}
	return out.String()
}
