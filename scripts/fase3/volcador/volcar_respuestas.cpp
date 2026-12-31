// volcar_respuestas: como volcar_capas (Fase 2), pero mide DENTRO de una respuesta ya escrita y guarda medias.
//
// Entrada: .jsonl con {"id", "prefijo", "respuesta"} por línea. El prefijo es la plantilla de chat hasta justo
//          antes de responder (sin el prompt de personaje); la respuesta es el texto que se mide.
// Salida:  <salida>.npy  float32 [n, 4 tramos, n_capas, n_embd]
//            tramo 0  último token del prefijo: no ha visto la respuesta. Con la misma pregunta debe salir igual
//                     para todas las voces; sirve para comprobar que se mide donde se cree.
//            tramo 1  media de TODOS los tokens de la respuesta (con este se calcula el vector)
//            tramo 2  media de los primeros N_INICIO tokens
//            tramo 3  media del resto (contra el 2: ¿la dirección es estable a lo largo de la respuesta?)
//          <salida>.tokens.jsonl  id, tokens del prefijo y tokens de la respuesta
//
// «Capa l» = ENTRADA de la capa l, media de los 4 flujos residuales (igual que en la Fase 2).
// Variable de entorno TROZO: tokens de la respuesta por decode (0, por defecto = todos; ver abajo).
// Uso: volcar_respuestas <entrada.jsonl> <salida.npy> -- -m modelo.gguf [flags de llama.cpp]

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static const int N_TRAMOS = 4, N_INICIO = 16;

// Cabecera .npy versión 1.0, float32 little-endian en orden C (la misma de volcar_capas)
static void escribir_cabecera_npy(FILE * f, const std::vector<long> & forma) {
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (long x : forma) dict += std::to_string(x) + ", ";
    dict += "), }";
    size_t total = 10 + dict.size() + 1;
    dict += std::string((64 - total % 64) % 64, ' ') + "\n";
    const unsigned short hlen = (unsigned short) dict.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hlen, 2, 1, f);
    fwrite(dict.data(), 1, dict.size(), f);
}

int main(int argc, char ** argv) {
    if (argc < 4 || strcmp(argv[3], "--") != 0) {
        fprintf(stderr, "uso: %s <entrada.jsonl> <salida.npy> -- -m modelo.gguf [flags]\n", argv[0]);
        return 1;
    }
    const std::string ruta_in = argv[1], ruta_out = argv[2];
    const char * tz = getenv("TROZO");
    const int trozo = tz ? atoi(tz) : 0;
    std::vector<json> filas;
    {
        std::ifstream in(ruta_in);
        std::string linea;
        while (std::getline(in, linea)) if (!linea.empty()) filas.push_back(json::parse(linea));
    }
    if (filas.empty()) { fprintf(stderr, "entrada vacía: %s\n", ruta_in.c_str()); return 1; }

    std::vector<char *> args = { argv[0] };
    for (int i = 4; i < argc; ++i) args.push_back(argv[i]);
    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) { fprintf(stderr, "no se pudo cargar el modelo\n"); return 1; }

    const int n_capas = llama_model_n_layer(model), n_embd = llama_model_n_embd(model);
    for (int il = 0; il < n_capas; ++il) llama_set_embeddings_layer_inp(ctx, il, true);

    FILE * f = fopen(ruta_out.c_str(), "wb");
    if (!f) { fprintf(stderr, "no se puede escribir %s\n", ruta_out.c_str()); return 1; }
    escribir_cabecera_npy(f, { (long) filas.size(), N_TRAMOS, n_capas, n_embd });
    std::ofstream meta(ruta_out.substr(0, ruta_out.size() - 4) + ".tokens.jsonl");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<float> sal((size_t) N_TRAMOS * n_capas * n_embd);
    std::vector<double> suma((size_t) 3 * n_capas * n_embd);
    for (size_t p = 0; p < filas.size(); ++p) {
        // El prefijo trae tokens de control (<|im_start|>); la respuesta es texto y nunca debe convertirse en uno
        std::vector<llama_token> toks = common_tokenize(vocab, filas[p]["prefijo"].get<std::string>(), false, true);
        const int np = (int) toks.size();
        const auto resp = common_tokenize(vocab, filas[p]["respuesta"].get<std::string>(), false, false);
        toks.insert(toks.end(), resp.begin(), resp.end());
        const int n = (int) toks.size();
        // Todo en un solo ubatch: así no hay dudas de qué fila es cada token
        if (np < 1 || (int) resp.size() <= N_INICIO || n > (int) llama_n_ubatch(ctx)) {
            fprintf(stderr, "fila %zu: %d + %zu tokens fuera de rango (máx. %d)\n", p, np, resp.size(), (int) llama_n_ubatch(ctx));
            return 1;
        }
        // El prefijo va en su propio decode, como al generar: así no puede depender de la respuesta. Después, la
        // respuesta entera (TROZO=0) o de TROZO en TROZO tokens (1 = igual que generando; lento, para comprobar).
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fill(suma.begin(), suma.end(), 0.0);
        for (int ini = 0; ini < n; ) {
            const int fin = ini < np ? np : (trozo > 0 ? std::min(n, ini + trozo) : n);
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + ini, fin - ini)) != 0) {
                fprintf(stderr, "fallo al decodificar la fila %zu\n", p);
                return 1;
            }
            for (int il = 0; il < n_capas; ++il) {
                const float * capa = llama_get_embeddings_layer_inp(ctx, il);   // [fin - ini, n_embd]
                for (int t = std::max(ini, np - 1); t < fin; ++t) {
                    const int k = t < np ? 0 : (t < np + N_INICIO ? 1 : 2);     // prefijo | inicio | resto
                    double * dst = &suma[((size_t) k * n_capas + il) * n_embd];
                    const float * src = capa + (size_t) (t - ini) * n_embd;
                    for (int e = 0; e < n_embd; ++e) dst[e] += src[e];
                }
            }
            ini = fin;
        }
        const size_t bloque = (size_t) n_capas * n_embd;
        const int nr = n - np;
        for (size_t e = 0; e < bloque; ++e) {
            const double a = suma[bloque + e], b = suma[2 * bloque + e];
            sal[e]              = (float) suma[e];
            sal[bloque + e]     = (float) ((a + b) / nr);
            sal[2 * bloque + e] = (float) (a / N_INICIO);
            sal[3 * bloque + e] = (float) (b / (nr - N_INICIO));
        }
        fwrite(sal.data(), sizeof(float), sal.size(), f);
        meta << json{ { "id", filas[p]["id"] }, { "n_prefijo", np }, { "n_respuesta", (int) resp.size() } }.dump() << "\n";
        if ((p + 1) % 25 == 0 || p + 1 == filas.size()) fprintf(stderr, "  %zu/%zu respuestas\n", p + 1, filas.size());
    }
    fclose(f);
    llama_backend_free();
    return 0;
}
