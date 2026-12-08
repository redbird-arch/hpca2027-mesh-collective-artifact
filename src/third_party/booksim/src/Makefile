# $Id $

# Copyright (c) 2007-2015, Trustees of The Leland Stanford Junior University
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
# Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

LEX = flex
YACC   = bison -y
DEFINE =
INCPATH = -I. -Iarbiters -Iallocators -Irouters -Inetworks -Ipower -Idsent
CPPFLAGS += -Wall $(INCPATH) $(DEFINE)
CPPFLAGS += -O3
CPPFLAGS += -g
LFLAGS +=

PROG := booksim

# simulator source files
CPP_SRCS = $(wildcard *.cpp) $(wildcard */*.cpp)
CPP_HDRS = $(wildcard *.hpp) $(wildcard */*.hpp)
CPP_DEPS = $(CPP_SRCS:.cpp=.d)
CPP_OBJS = $(CPP_SRCS:.cpp=.o)

LEX_SRCS = lex.yy.c
LEX_OBJS = lex.yy.o

YACC_SRCS = y.tab.c
YACC_HDRS = y.tab.h
YACC_OBJS = y.tab.o

# DSENT source files (.cc)
DSENT_DIRS_TO_COMPILE := util tech io \
                   model model/timing_graph \
                   model/std_cells \
                   model/electrical \
                   model/electrical/router \
                   model/optical \
                   model/optical_graph \
                   model/network \
                   model/network/ATAC
DSENT_DIRS = $(patsubst %,dsent/%,$(DSENT_DIRS_TO_COMPILE))
DSENT_SRCS = $(foreach dir, $(DSENT_DIRS), $(wildcard $(dir)/*.cc))
DSENT_OBJS = $(DSENT_SRCS:%.cc=%.o)
DSENT_CXXFLAGS = -O2 -g -pedantic -Wall -W -Idsent
LIB_UTIL = dsent/libutil/libutil.a

OBJS :=  $(CPP_OBJS) $(DSENT_OBJS) dsent/DSENT.o $(LEX_OBJS) $(YACC_OBJS)

.PHONY: clean

all: $(PROG)

$(PROG): $(OBJS) $(LIB_UTIL)
	 $(CXX) $(LFLAGS) -Ldsent/libutil $(OBJS) -o $@ -lutil

$(LEX_SRCS): config.l
	$(LEX) $<

$(YACC_SRCS) $(YACC_HDRS): config.y
	$(YACC) -d $<

$(LEX_OBJS): $(LEX_SRCS) $(YACC_HDRS)
	$(CC) $(CPPFLAGS) -c $< -o $@

$(YACC_OBJS): $(YACC_SRCS)
	$(CC) $(CPPFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CPPFLAGS) -MMD -c $< -o $@

# DSENT .cc compilation rule
dsent/%.o: dsent/%.cc
	$(CXX) $(DSENT_CXXFLAGS) -c $< -o $@

# Build libutil.a via sub-Makefile
$(LIB_UTIL):
	$(MAKE) -C dsent/libutil

clean:
	rm -f $(YACC_SRCS) $(YACC_HDRS)
	rm -f $(LEX_SRCS)
	rm -f $(CPP_DEPS)
	rm -f $(CPP_OBJS) $(LEX_OBJS) $(YACC_OBJS)
	rm -f $(DSENT_OBJS) dsent/DSENT.o
	rm -f $(PROG)
	$(MAKE) -C dsent/libutil clean

distclean: clean
	rm -f *~ */*~
	rm -f *.o */*.o
	rm -f *.d */*.d

-include $(CPP_DEPS)
