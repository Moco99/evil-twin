// volcar_capas: pasa cada prompt por el modelo y guarda el residual de cada capa en un .npy.
//
// No calcula nada: solo lee vectores. Toda la matemática (medias, direcciones, gráficas) se hace
// en Python sobre el .npy. Usa la API pública de llama.cpp llama_get_embeddings_layer_inp(ctx, il),
// que en Qwen4 devuelve la entrada de la capa il como la MEDIA de los 4 flujos residuales
// (hyper-connections), un vector de n_embd = 2048 por token.
//
// Entrada: un .jsonl con un objeto por línea {"id": "...", "texto": "..."}; el texto ya viene
//          con la plantilla de chat aplicada (la aplica Python, a la vista).
// Salida:  <salida>.npy  float32 de forma [n_prompts, n_pos, n_capas, n_embd]
//          con las n_pos últimas posiciones de cada prompt (la última es la que va justo antes
//          de que el modelo empiece a responder).
//          <salida>.tokens.jsonl  id, número de tokens y las piezas de las últimas n_pos posiciones.
//
// Uso: volcar_capas <prompts.jsonl> <salida.npy> <n_pos> -- -m modelo.gguf [flags de llama.cpp]

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// Cabecera .npy versión 1.0 (formato documentado de numpy), datos float32 little-endian en orden C
static void escribir_cabecera_npy(FILE * f, const std::vector<long> & forma) {
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < forma.size(); ++i) {
        dict += std::to_string(forma[i]) + ", ";
    }
    dict += "), }";
    size_t total = 10 + dict.size() + 1;
    dict += std::string((64 - total % 64) % 64, ' ') + "\n";
    const unsigned short hlen = (unsigned short) dict.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hlen, 2, 1, f);
    fwrite(dict.data(), 1, dict.size(), f);
}

int main(int argc, char ** argv) {
    if (argc < 5 || strcmp(argv[4], "--") != 0) {
        fprintf(stderr, "uso: %s <prompts.jsonl> <salida.npy> <n_pos> -- -m modelo.gguf [flags]\n", argv[0]);
        return 1;
    }
    const std::string ruta_in = argv[1], ruta_out = argv[2];
    const int n_pos = std::stoi(argv[3]);

    std::vector<json> prompts;
    {
        std::ifstream in(ruta_in);
        std::string linea;
        while (std::getline(in, linea)) {
            if (!linea.empty()) prompts.push_back(json::parse(linea));
        }
    }

    // El resto de argumentos son los de siempre de llama.cpp (-m, -ngl, -c, ...)
    std::vector<char *> args = { argv[0] };
    for (int i = 5; i < argc; ++i) args.push_back(argv[i]);
    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) { fprintf(stderr, "no se pudo cargar el modelo\n"); return 1; }

    const int n_capas = llama_model_n_layer(model);
    const int n_embd  = llama_model_n_embd(model);
    for (int il = 0; il < n_capas; ++il) llama_set_embeddings_layer_inp(ctx, il, true);

    FILE * f = fopen(ruta_out.c_str(), "wb");
    escribir_cabecera_npy(f, { (long) prompts.size(), n_pos, n_capas, n_embd });
    std::ofstream meta(ruta_out.substr(0, ruta_out.size() - 4) + ".tokens.jsonl");

    std::vector<float> fila((size_t) n_pos * n_capas * n_embd);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    for (size_t p = 0; p < prompts.size(); ++p) {
        const std::string texto = prompts[p]["texto"];
        // add_special=false: la plantilla ya trae sus tokens; parse_special=true: <|im_start|> es un token
        std::vector<llama_token> toks = common_tokenize(vocab, texto, false, true);
        const int n = (int) toks.size();
        if (n < n_pos || n > (int) llama_n_batch(ctx)) {
            fprintf(stderr, "prompt %zu: %d tokens fuera de rango\n", p, n);
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), n)) != 0) {
            fprintf(stderr, "fallo al decodificar el prompt %zu\n", p);
            return 1;
        }
        json piezas = json::array();
        for (int k = 0; k < n_pos; ++k) {
            const int t = n - n_pos + k;  // posición en el prompt
            piezas.push_back(common_token_to_piece(ctx, toks[t]));
            for (int il = 0; il < n_capas; ++il) {
                const float * capa = llama_get_embeddings_layer_inp(ctx, il);  // [n_tokens, n_embd]
                memcpy(&fila[((size_t) k * n_capas + il) * n_embd], capa + (size_t) t * n_embd, n_embd * sizeof(float));
            }
        }
        fwrite(fila.data(), sizeof(float), fila.size(), f);
        meta << json{ { "id", prompts[p].value("id", std::to_string(p)) }, { "n_tokens", n }, { "ultimas", piezas } }.dump() << "\n";
        if ((p + 1) % 25 == 0 || p + 1 == prompts.size()) fprintf(stderr, "  %zu/%zu prompts\n", p + 1, prompts.size());
    }
    fclose(f);
    llama_backend_free();
    return 0;
}
