import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import com.fasterxml.jackson.databind.*;
import com.fasterxml.jackson.dataformat.cbor.CBORFactory;
import com.machinezoo.sourceafis.*;

/** Line-oriented local adapter; SourceAFIS owns ALL extraction and matching.
 * API and template schema: https://sourceafis.machinezoo.com/java
 * https://sourceafis.machinezoo.com/template . Pinned 3.18.1, Apache-2.0.
 */
public class LayerStackMatcher {
    public static void main(String[] args) throws Exception {
        ObjectMapper json = new ObjectMapper();
        ObjectMapper cbor = new ObjectMapper(new CBORFactory());
        Map<String, FingerprintTemplate> templates = new HashMap<>();
        // A matcher owns a sizable edge index. Bound the cache independently of
        // the number of images/variants in an ablation run. Eviction only causes
        // recomputation by SourceAFIS; it does not change any matching scores.
        Map<String, FingerprintMatcher> matchers = new LinkedHashMap<>(16, 0.75f, true) {
            @Override protected boolean removeEldestEntry(Map.Entry<String, FingerprintMatcher> eldest) {
                return size() > 8;
            }
        };
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        while ((line = in.readLine()) != null) {
            Map<String,Object> result = new LinkedHashMap<>();
            try {
                JsonNode request = json.readTree(line);
                String op = request.path("op").asText();
                if (op.equals("extract")) {
                    String id = request.get("id").asText();
                    byte[] encoded = Files.readAllBytes(Paths.get(request.get("path").asText()));
                    var image = new FingerprintImage(encoded, new FingerprintImageOptions().dpi(request.path("ppi").asDouble(500)));
                    var template = new FingerprintTemplate(image);
                    templates.put(id, template);
                    matchers.remove(id);
                    result.put("template", cbor.readTree(template.toByteArray()));
                } else if (op.equals("match")) {
                    String probe = request.get("probe").asText();
                    String gallery = request.get("gallery").asText();
                    if (!templates.containsKey(probe) || !templates.containsKey(gallery))
                        throw new IllegalArgumentException("unknown template id");
                    var matcher = matchers.computeIfAbsent(probe, k -> new FingerprintMatcher(templates.get(k)));
                    result.put("score", matcher.match(templates.get(gallery)));
                } else if (op.equals("clear")) {
                    templates.clear(); matchers.clear();
                } else throw new IllegalArgumentException("unknown op");
                result.put("ok", true);
            } catch (Exception ex) {
                result.put("ok", false);
                result.put("error", ex.getClass().getSimpleName()+": "+ex.getMessage());
            }
            System.out.println(json.writeValueAsString(result));
            System.out.flush();
        }
    }
}
