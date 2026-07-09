#include "graph.h"

yolox_stem_graph gr;

int main(int argc, char** argv) {
    gr.init();
    gr.run(1);
    gr.wait();
    gr.end();
    return 0;
}